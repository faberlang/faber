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
//! writes a human summary to stderr. A completed run returns zero regardless of its verdicts; an
//! empty, all-not-applicable or failing summary is still a completed run, and consumers read the
//! rows. Setup and configuration failures retain their classified exits.
//!
//! Bad configuration and workspace/write failures terminate through the parent's `fail_*` helpers.
//! Other fixture, compiler, tool, and comparison failures become case rows. A bounded run timeout
//! always fails the case. In-process API
//! compilation has no such deadline. Recipes can write files, create symlinks, and launch arbitrary
//! tools, so the workspace is not a security sandbox.

use super::fixture::{Fixture, stdin_stream};
use super::{
    Case, Outcome, SUITE_STEP_TIMEOUT, SuiteTarget, is_check_only_library_candidate,
    is_library_shaped, judge_lower_pass, library_probe_run_args, ms, run_bounded,
    runner_lower_args, summary_status,
};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Stack for a corpus worker thread: far above the 2 MiB spawn default, so the
/// in-process compile of a legally nested file meets the compiler's own depth
/// budgets before it meets the end of its stack. The clif-jit child route gives
/// its case thread the same headroom (`package::clif_cases`).
const CASE_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Format a diagnostic for substring matching, preserving its available lookup identity.
///
/// A lookup key contributes the diagnostic code before the rendered message. Without a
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

impl<'a> Paths<'a> {
    /// The path bindings for one case's staged source and build artifact.
    fn for_case(
        suite: &'a Path,
        workspace: &'a Path,
        recipe: &'a SuiteTarget,
        case_dir: &'a Path,
        source: &'a Path,
        artifact: &'a Path,
    ) -> Self {
        Self {
            suite,
            workspace,
            runtime: recipe.runtime.as_deref(),
            case_dir,
            source,
            artifact,
        }
    }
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
/// build durations, not elapsed wall time or product-build time. Every completed summary returns;
/// verdicts, including failures or an entirely inapplicable selection, are read from its rows.
///
/// # Panics
///
/// Resumes a worker panic on the calling thread so that incomplete rows cannot appear successful.
pub(super) fn execute(
    cases: &[Case],
    suite: &Path,
    target: &str,
    recipe: &SuiteTarget,
    faber: &Path,
    library_home: Option<&Path>,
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
        execute_roundtrip(cases, target, library_home, discover_ms, started);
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
    let mut refusals = super::RefusalTally::default();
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
            let spawned = std::thread::Builder::new()
                .stack_size(CASE_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    let mut rows = Vec::new();
                    loop {
                        // Only index allocation is shared here; joining the workers publishes
                        // their returned rows. No result data depends on ordering through
                        // this atomic.
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(case) = cases.get(index) else {
                            break;
                        };
                        let (row, case_build_ms) = run_case_row(
                            case,
                            index,
                            target,
                            mode,
                            recipe,
                            faber,
                            suite,
                            workspace,
                            prepare,
                            library_home,
                        );
                        rows.push((index, row, case_build_ms));
                    }
                    rows
                });
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(error) => super::fail_unavailable(&format!(
                    "cannot start a corpus worker thread: {error}"
                )),
            }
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
        row["fingerprint"] = json!(cases[index].fingerprint());
        match row["status"].as_str() {
            Some("pass") => passed += 1,
            Some("refused") => refusals.record(&mut row),
            Some("not-applicable") => not_applicable += 1,
            _ => failed += 1,
        }
        println!("{row}");
    }
    let refused = refusals.total();
    let status = summary_status(passed, refused, failed);
    // WHY: harnesses and unit proofs grep leg logs for `failed: <n>`; the
    // compact JSON summary cannot carry that literal. stdout is a JSON-lines
    // stream that parsers consume line by line, so the human summary goes to
    // stderr and stdout stays pure JSON.
    eprintln!(
        "corpus {target} summary: {} case(s): {passed} passed, {refused} refused ({} designed, {} not-yet, {} never), {not_applicable} not-applicable, failed: {failed} [{status}]",
        cases.len(),
        refusals.designed(),
        refusals.not_yet(),
        refusals.never(),
    );
    if !refusals.by_feature().is_empty() {
        eprintln!(
            "corpus {target} refusals by feature: {}",
            refusals.format_by_feature()
        );
    }
    println!(
        "{}",
        json!({
            "schema":1,"type":"summary","target":target,"cases":cases.len(),
            "passed":passed,"refused":refused,
            "refused_designed":refusals.designed(),"refused_not_yet":refusals.not_yet(),
            "refused_never":refusals.never(),
            "refusal_features":refusals.by_feature(),
            "not_applicable":not_applicable,"failed":failed,
            "workers":workers,
            "status":status,
            "prepare_command":prepare.as_ref().and_then(|item| item.as_ref().ok())
                .map(|item| json!({"argv":&item.0,"cwd":workspace})),
            "timing_ms":{"discover":discover_ms,"prepare":prepare_ms,"build":build_ms,"total":ms(started)}
        })
    );
}

/// Roundtrip lane in a build without the Faber re-emitter: the lane cannot
/// run at all, which is an availability exit rather than a case failure —
/// no case is judged, so none may pass or fail.
#[cfg(not(feature = "hir-faber"))]
fn execute_roundtrip(
    _cases: &[Case],
    target: &str,
    _library_home: Option<&Path>,
    _discover_ms: f64,
    _started: Instant,
) {
    super::fail_unavailable(&format!(
        "[targets.{target}] roundtrip requires a faber build with feature `hir-faber`"
    ));
}

/// Judge one roundtrip case against its own reject tokens: compile the source, re-emit the
/// result, and compare the two emissions for stability.
///
/// The case's resolved `reject_tokens` are the only oracle consulted, so a target-specific pin
/// (for example `E1137` for this lane) is what decides the row; the shared header identities of
/// another target never substitute for it.
#[cfg(feature = "hir-faber")]
pub(super) fn roundtrip_case_verdict(
    case: &Case,
    first_session: &radix::module::driver::Session,
    emit_pack: &radix::module::locale::LocalePack,
    second_session: &radix::module::driver::Session,
) -> super::Verdict {
    use radix::module::driver::{AnalyzeRequest, analyze_source, reemit_faber};

    let source = fs::read_to_string(&case.input);
    let first = source.as_ref().map(|source| {
        reemit_faber(
            first_session,
            emit_pack,
            &case.input.display().to_string(),
            source,
        )
    });
    let failure = match first {
        Err(error) => Some(format!("cannot read source: {error}")),
        Ok(first)
            if first
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.is_error()) =>
        {
            Some(format!(
                "first Faber compile failed: {}",
                emit_diagnostic_summaries(&first.diagnostics)
            ))
        }
        Ok(first) => match first.output.as_ref() {
            None => Some(format!(
                "first Faber compile failed: {}",
                emit_diagnostic_summaries(&first.diagnostics)
            )),
            Some(first_output) => {
                let first_code = &first_output.code;
                let second = reemit_faber(
                    second_session,
                    emit_pack,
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
                    Some(_) if source.as_ref().is_ok_and(|source| source.trim().is_empty()) => {
                        Some("source file was unexpectedly empty".to_owned())
                    }
                    Some(_) => None,
                }
            }
        },
    };
    let canonical_rejection = if failure.is_none() && !case.target.reject_tokens.is_empty() {
        match source.as_ref() {
            Ok(source) => match analyze_source(
                first_session,
                &case.input.display().to_string(),
                source,
                AnalyzeRequest::default(),
            ) {
                Err(diagnostics) => super::judge_reject_diagnostic_tokens(
                    &case.target.reject_tokens,
                    false,
                    &emit_diagnostic_summaries(&diagnostics),
                ),
                Ok(_) => None,
            },
            Err(_) => None,
        }
    } else {
        None
    };
    canonical_rejection
        .or_else(|| {
            super::judge_reject_diagnostic_tokens(
                &case.target.reject_tokens,
                failure.is_none(),
                failure.as_deref().unwrap_or_default(),
            )
        })
        .unwrap_or_else(|| match failure {
            Some(reason) => super::judge_compile_failure(case, &reason),
            None => ("pass", None, None),
        })
}

/// Compile twice and compare emitted Faber for stability, without executing the program.
/// Diagnostic oracles and named capability refusals use the shared judge; no target outcome
/// or phase is inherited. Every completed run prints a summary and returns normally.
#[cfg(feature = "hir-faber")]
fn execute_roundtrip(
    cases: &[Case],
    target: &str,
    library_home: Option<&Path>,
    discover_ms: f64,
    started: Instant,
) {
    use radix::module::driver::Session;
    use radix::module::locale::latin_locale_pack;

    let first_session = Session::new(corpus_locale_base_with_home(library_home));
    let emit_pack = latin_locale_pack();
    let second_session = Session::new(
        corpus_locale_base_with_home(library_home).with_resolved_locale_pack(emit_pack.clone()),
    );
    let mut passed = 0;
    let mut refusals = super::RefusalTally::default();
    let mut not_applicable = 0;
    let mut failed = 0;
    for case in cases {
        let case_started = Instant::now();
        let (status, phase, reason, refusal) = if case.target.outcome.judged().is_some() {
            let (status, reason, refusal) =
                roundtrip_case_verdict(case, &first_session, &emit_pack, &second_session);
            match status {
                "pass" => passed += 1,
                "refused" => {}
                _ => failed += 1,
            }
            (status, Some("emit"), reason, refusal)
        } else {
            not_applicable += 1;
            ("not-applicable", None, case.target.reason.clone(), None)
        };
        let mut value = json!({
            "schema":1,"type":"case","case":case.id,"fingerprint":case.fingerprint(),"target":target,
            "status":status,"phase":phase,"reason":reason,
            "timing_ms":{"emit":ms(case_started),"total":ms(case_started)}
        });
        super::stamp_refusal(&mut value, refusal);
        if value["status"].as_str() == Some("refused") {
            refusals.record(&mut value);
        }
        println!("{value}");
    }
    let refused = refusals.total();
    let group_declared_noop = !cases.is_empty()
        && cases.iter().all(|case| {
            case.target.group_declared_noop && matches!(case.target.outcome, Outcome::NotApplicable)
        });
    let status = if failed != 0 {
        "fail"
    } else if group_declared_noop {
        "pass"
    } else {
        summary_status(passed, refused, failed)
    };
    println!(
        "{}",
        json!({
            "schema":1,"type":"summary","target":target,"cases":cases.len(),
            "passed":passed,"refused":refused,
            "refused_designed":refusals.designed(),"refused_not_yet":refusals.not_yet(),
            "refused_never":refusals.never(),
            "not_applicable":not_applicable,"failed":failed,
            "workers":1,
            "status":status,
            "timing_ms":{"discover":discover_ms,"prepare":0.0,"build":0.0,"total":ms(started)}
        })
    );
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
    library_home: Option<&Path>,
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
            library_home,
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
/// Shared borrow of one case's immutable inputs for the `run_case` stages.
struct CaseCtx<'a> {
    case: &'a Case,
    target: &'a str,
    mode: &'a str,
    recipe: &'a SuiteTarget,
    faber: &'a Path,
    suite: &'a Path,
    workspace: &'a Path,
    case_dir: &'a Path,
    source: &'a Path,
    library_home: Option<&'a Path>,
    started: Instant,
}

/// The emission route decisions made once before any command runs.
struct EmitRoute {
    api_target: Option<radix::module::Target>,
    package_build: bool,
    thread_sweep: bool,
}

/// Everything a successful emission leaves for staging, building, and running.
struct Emitted {
    code: String,
    object_bytes: Option<Vec<u8>>,
    emit_stderr: Vec<u8>,
    emit_ms: f64,
    emit_command: Value,
    artifact: PathBuf,
    package_linked: bool,
    package_modules: Vec<PathBuf>,
}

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
    library_home: Option<&Path>,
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
    let emitting = Instant::now();
    let ctx = CaseCtx {
        case,
        target,
        mode,
        recipe,
        faber,
        suite,
        workspace,
        case_dir: &case_dir,
        source: &source,
        library_home,
        started,
    };
    if let Some(row) = header_diagnostics_check(&ctx, emitting) {
        return row;
    }
    let route = select_emit_route(case, target, mode, recipe);
    let emitted = match emit_case(&ctx, &route, emitting) {
        Ok(emitted) => emitted,
        Err(row) => return row,
    };
    if !emitted.package_modules.is_empty() {
        return build_package_modules(
            case,
            target,
            mode,
            recipe,
            &PackageModules {
                suite,
                workspace,
                case_dir: &case_dir,
                modules: &emitted.package_modules,
            },
            emitted.emit_command,
            emitted.emit_ms,
            started,
            build_total_ms,
        );
    }
    if !matches!(mode, "external" | "build") {
        let (status, reason) = ("pass", None);
        let mut row = result(case, target, status, "emit", reason, None, started);
        row["timing_ms"]["emit"] = json!(emitted.emit_ms);
        return row;
    }
    let mut row = result(case, target, "fail", "build", None, None, started);
    row["emit_command"] = emitted.emit_command.clone();
    row["timing_ms"]["emit"] = json!(emitted.emit_ms);
    let mut artifact = emitted.artifact.clone();
    let mut package_linked = emitted.package_linked;
    if !route.thread_sweep && stage_and_build(&ctx, &emitted, &mut row, build_total_ms) {
        return row;
    }
    run_and_judge(
        &ctx,
        &route,
        &mut row,
        &mut artifact,
        &mut package_linked,
        &emitted.emit_stderr,
        build_total_ms,
    );
    row
}

/// Judge header oracles through the shared front-end check before any external
/// target route. `Some` is a terminal row; a clean check returns `None`.
fn header_diagnostics_check(ctx: &CaseCtx<'_>, emitting: Instant) -> Option<Value> {
    let case = ctx.case;
    let target = ctx.target;
    let faber = ctx.faber;
    let library_home = ctx.library_home;
    let started = ctx.started;
    if !(case.input.is_file() && !case.target.reject_tokens.is_empty()) {
        return None;
    }
    // The service API and some target-specific emitters accept a test-only
    // source as an empty program, while the CLI check path owns its PKG001
    // refusal. Judge header oracles through that shared front-end path before
    // entering any external target route; a clean check still proceeds to the
    // selected backend, whose target-specific diagnostics remain observable.
    let mut check_args = vec![
        faber.display().to_string(),
        "check".to_owned(),
        case.input.display().to_string(),
    ];
    super::append_library_home_args(&mut check_args, library_home);
    let checked = run_bounded(
        Command::new(faber)
            .args(&check_args[1..])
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
            let verdict = judge_api_emit_failure(case, &check_diagnostics);
            let mut row = judged_result(case, target, verdict, "emit", Some(&check_args), started);
            row["emit"] = json!({"input":case.input,"diagnostics_check":true});
            row["timing_ms"]["emit"] = json!(ms(emitting));
            Some(row)
        }
        Ok(_) => None,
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
            Some(row)
        }
    }
}

/// Decide the emission route once: API compile, package build, thread sweep.
fn select_emit_route(case: &Case, target: &str, mode: &str, recipe: &SuiteTarget) -> EmitRoute {
    let api_target = (!matches!(mode, "mir") && case.input.is_file())
        .then(|| external_target(target))
        .flatten();
    // A package-directory input has no single source file to emit: `faber build`
    // emits and links the package in one step and prints the artifact path, so the
    // file-shaped emit and the recipe build are both replaced by that command.
    let package_build = (case.input.is_dir()
        || recipe.product
        || api_target.is_some_and(|api_target| {
            matches!(
                api_target,
                radix::module::Target::HirC
                    | radix::module::Target::HirGo
                    | radix::module::Target::HirTypeScript
                    | radix::module::Target::HirPython
            ) && faber_cli::package::use_package_compiler_for_build(api_target, &case.input, false)
        }))
        && matches!(mode, "external" | "build");
    // A recipe whose emitted program bakes the worker count into the artifact
    // sweeps by emitting and rebuilding once per count instead of appending
    // `--threads` to the run command. A package build takes `--threads N` on the
    // build command itself and repeats for each count.
    let thread_sweep =
        matches!(mode, "external") && case.target.threads.is_some() && recipe.emit_threads;
    EmitRoute {
        api_target,
        package_build,
        thread_sweep,
    }
}

/// Emit one case by its selected route. `Ok` carries the emitted code and
/// timings; `Err` is a finished failure or emit-pin row.
fn emit_case(ctx: &CaseCtx<'_>, route: &EmitRoute, emitting: Instant) -> Result<Emitted, Value> {
    let case = ctx.case;
    let target = ctx.target;
    let mode = ctx.mode;
    let recipe = ctx.recipe;
    let faber = ctx.faber;
    let case_dir = ctx.case_dir;
    let library_home = ctx.library_home;
    let started = ctx.started;
    let extension = recipe.extension.as_deref().unwrap_or("txt");
    // Binary emit (the `clif` object): the API output carries bytes the text
    // channel cannot, so they travel here and replace the text on write.
    #[allow(unused_mut)]
    let mut object_bytes: Option<Vec<u8>> = None;
    let mut artifact = case_dir.join("program");
    // What the package build produced decides which recipe steps still apply: a
    // linked artifact replaces them, an emitted source file or a module set goes
    // through the same recipe build (and run) as a single-file emit.
    let mut package_linked = false;
    let mut package_modules: Vec<PathBuf> = Vec::new();
    let (emitted_code, emit_stderr, emit_ms, emit_command) = if route.thread_sweep {
        // The run loop below emits per count with the count fixed; nothing has
        // been emitted yet.
        (String::new(), Vec::new(), 0.0, Value::Null)
    } else if route.package_build {
        let out_dir = if target == "python" {
            case_dir.join("python-build")
        } else {
            case_dir.to_path_buf()
        };
        let mut build_args = vec![
            faber.display().to_string(),
            "build".to_owned(),
            "-t".to_owned(),
            recipe.emit.as_deref().unwrap_or("").to_owned(),
            case.input.display().to_string(),
            "--out-dir".to_owned(),
            out_dir.display().to_string(),
        ];
        if target == "python" {
            build_args.push("--package".to_owned());
        }
        super::append_library_home_args(&mut build_args, library_home);
        if recipe.release {
            build_args.push("--release".to_owned());
        }
        let built = run_bounded(
            Command::new(faber)
                .args(&build_args[1..])
                .current_dir(case_dir),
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
                if target != "c" || !recipe.product {
                    lower_library_detour_with_probe(
                        case,
                        faber,
                        &mut row,
                        true,
                        None,
                        library_home,
                    );
                }
                return Err(row);
            }
        };
        let judged_phase = "build";
        let printed =
            printed_artifact(&output).map(|path| classify_package_product(path, extension));
        if !output.status.success() || !case.target.reject_tokens.is_empty() {
            let verdict = judge_phase(case, judged_phase, &output);
            let mut row = judged_result(
                case,
                target,
                verdict,
                judged_phase,
                Some(&build_args),
                started,
            );
            row["exit"] = json!(output.status.code());
            row["timing_ms"]["emit"] = json!(emit_ms);
            // A failed C product build may mean the plugin or runtime is unavailable;
            // a lower-only probe must not hide that failure.
            if target != "c" || !recipe.product {
                lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
            }
            return Err(row);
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
            Some(PackageProduct::Source(path)) if target == "python" => {
                artifact = path;
                package_linked = true;
            }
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
                lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
                return Err(row);
            }
        }
        (
            package_code,
            output.stderr,
            emit_ms,
            json!({"argv":build_args,"cwd":case_dir}),
        )
    } else if let Some(api_target) = route.api_target {
        let compilation = compile_api_emit(
            case,
            api_target,
            &corpus_locale_base_with_home(library_home),
        );
        let emit_ms = ms(emitting);
        let emitted_code = match compilation.output {
            Some(output) => {
                #[cfg(feature = "mir-clif")]
                if let radix::module::Output::ClifObject(object) = &output {
                    object_bytes = Some(object.bytes.clone());
                }
                radix::services::output_code(output)
            }
            None => {
                let verdict = judge_api_emit_diagnostics_failure(case, &compilation.diagnostics);
                let mut row = judged_result(case, target, verdict, "emit", None, started);
                row["emit"] = json!({"api_target":api_target.as_str(),"input":case.input});
                row["timing_ms"]["emit"] = json!(emit_ms);
                lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
                return Err(row);
            }
        };
        if mode == "emit" || !case.target.reject_tokens.is_empty() {
            let verdict = judge_api_emit_success(case);
            let mut row = judged_result(case, target, verdict, "emit", None, started);
            row["emit"] = json!({"api_target":api_target.as_str(),"input":case.input});
            row["timing_ms"]["emit"] = json!(emit_ms);
            return Err(row);
        }
        let emit_stderr = format_api_emit_stderr(case, &compilation.diagnostics);
        (
            emitted_code,
            emit_stderr,
            emit_ms,
            json!({"api_target":api_target.as_str(),"input":case.input}),
        )
    } else {
        let mut emit_args = match mode {
            "mir" => vec![
                faber.display().to_string(),
                "debug".to_owned(),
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
        super::append_library_home_args(&mut emit_args, library_home);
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
                lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
                return Err(row);
            }
        };
        if mode == "emit" || !case.target.reject_tokens.is_empty() || !output.status.success() {
            let verdict = judge_phase(case, "emit", &output);
            let mut row = judged_result(case, target, verdict, "emit", Some(&emit_args), started);
            row["exit"] = json!(output.status.code());
            row["timing_ms"]["emit"] = json!(emit_ms);
            lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
            return Err(row);
        }
        let code = String::from_utf8_lossy(&output.stdout).into_owned();
        (
            code,
            output.stderr,
            emit_ms,
            json!({"argv":emit_args,"cwd":case.dir}),
        )
    };
    Ok(Emitted {
        code: emitted_code,
        object_bytes,
        emit_stderr,
        emit_ms,
        emit_command,
        artifact,
        package_linked,
        package_modules,
    })
}

/// Stage the emitted source and run the recipe build. `true` is a terminal row.
fn stage_and_build(
    ctx: &CaseCtx<'_>,
    emitted: &Emitted,
    row: &mut Value,
    build_total_ms: &mut f64,
) -> bool {
    let case = ctx.case;
    let target = ctx.target;
    let mode = ctx.mode;
    let recipe = ctx.recipe;
    let faber = ctx.faber;
    let case_dir = ctx.case_dir;
    let library_home = ctx.library_home;
    let started = ctx.started;
    let paths = Paths::for_case(
        ctx.suite,
        ctx.workspace,
        recipe,
        case_dir,
        ctx.source,
        &emitted.artifact,
    );
    let mut emitted_code = if target == "go" && !emitted.code.contains("func main()") {
        // Go links no runnable artifact from a package without `main`, and
        // corpus sources are frequently library-shaped; give Go an empty one
        // so the recipe build still produces something to run.
        format!("{}\nfunc main() {{}}\n", emitted.code)
    } else if target == "c" {
        c_check_only_library_entry(case, faber, &emitted.code, library_home)
    } else {
        emitted.code.clone()
    };
    if target == "python" && case.input.is_file() && !emitted.package_linked {
        let raw_source = match fs::read_to_string(&case.input) {
            Ok(source) => source,
            Err(error) => {
                *row = result(
                    case,
                    target,
                    "fail",
                    "setup",
                    Some(format!(
                        "cannot read Faber source for Python sibling modules: {error}"
                    )),
                    None,
                    started,
                );
                return true;
            }
        };
        match super::sibling::stage_python_modules(
            library_home,
            faber,
            &case.input,
            &raw_source,
            &emitted.code,
            case_dir,
            case.setup_timeout(),
            false,
        ) {
            Ok(code) => emitted_code = code,
            Err(error) => {
                *row = python_sibling_failure_result(case, target, error, started);
                return true;
            }
        }
    }
    let emitted_bytes = match &emitted.object_bytes {
        Some(bytes) => bytes.clone(),
        None => emitted_code.into_bytes(),
    };
    if !emitted.package_linked
        && let Err(error) = prepare_files(recipe, &paths, &emitted_bytes)
    {
        *row = result(case, target, "fail", "setup", Some(error), None, started);
        return true;
    }
    if emitted.package_linked {
        // The package build above already emitted and linked the artifact.
    } else if !recipe.build.is_empty() {
        let building = Instant::now();
        let build = run_command(&recipe.build, &paths, case_dir, None, case.setup_timeout());
        let build_ms = ms(building);
        *build_total_ms += build_ms;
        row["timing_ms"]["build"] = json!(build_ms);
        let (argv, output) = match build {
            Ok(item) => item,
            Err(reason) => {
                row["reason"] = json!(reason);
                lower_library_detour_with_probe(case, faber, row, true, None, library_home);
                return true;
            }
        };
        row["build_command"] = json!({"argv":argv,"cwd":case_dir});
        if !output.status.success() {
            let (status, reason, refusal) = judge_phase(case, "build", &output);
            row["status"] = json!(status);
            row["reason"] = json!(reason);
            super::stamp_refusal(row, refusal);
            row["exit"] = json!(output.status.code());
            lower_library_detour_with_probe(case, faber, row, true, None, library_home);
            return true;
        }
    }
    if mode == "build" {
        let (status, reason) = ("pass", Value::Null);
        row["status"] = json!(status);
        row["phase"] = json!("build");
        row["reason"] = reason;
        return true;
    }
    false
}

/// Run the target command per thread count and judge the run against the
/// goldens. Mutates the row in place; sweep artifacts land in `artifact`.
#[allow(clippy::too_many_arguments)]
fn run_and_judge(
    ctx: &CaseCtx<'_>,
    route: &EmitRoute,
    row: &mut Value,
    artifact: &mut PathBuf,
    package_linked: &mut bool,
    initial_emit_stderr: &[u8],
    build_total_ms: &mut f64,
) {
    let case = ctx.case;
    let target = ctx.target;
    let recipe = ctx.recipe;
    let faber = ctx.faber;
    let suite = ctx.suite;
    let workspace = ctx.workspace;
    let case_dir = ctx.case_dir;
    let source = ctx.source;
    let library_home = ctx.library_home;
    let started = ctx.started;
    let package_build = route.package_build;
    let thread_sweep = route.thread_sweep;
    row["phase"] = json!("run");
    let thread_counts = case.target.threads.clone().map_or_else(
        || vec![None],
        |counts| counts.into_iter().map(Some).collect(),
    );
    if case.target.threads.is_some() {
        row["thread_counts"] = json!(case.target.threads);
    }
    let running = Instant::now();
    let mut runs = Vec::with_capacity(thread_counts.len());
    for threads in thread_counts {
        let mut run_emit_stderr = initial_emit_stderr.to_vec();
        if let Some(threads) = threads
            && thread_sweep
        {
            // The artifact bakes this count, so emit and rebuild in place
            // before the run; the run command itself carries no `--threads`.
            let swept = {
                let paths = Paths::for_case(suite, workspace, recipe, case_dir, source, artifact);
                if package_build {
                    package_build_for_thread_count(
                        case,
                        target,
                        recipe,
                        faber,
                        &paths,
                        threads,
                        started,
                        library_home,
                    )
                } else {
                    emit_build_for_thread_count(
                        case,
                        target,
                        recipe,
                        faber,
                        &paths,
                        threads,
                        started,
                        library_home,
                    )
                    .map(|(emit_ms, build_ms, emit_record, emit_stderr)| {
                        SweptArtifact {
                            emit_ms,
                            build_ms,
                            emit_record,
                            emit_stderr,
                            linked_artifact: None,
                        }
                    })
                }
            };
            match swept {
                Ok(sweep) => {
                    row["emit_command"] = sweep.emit_record;
                    row["timing_ms"]["emit"] = json!(sweep.emit_ms);
                    run_emit_stderr = sweep.emit_stderr;
                    if !recipe.build.is_empty() {
                        row["timing_ms"]["build"] = json!(sweep.build_ms);
                        *build_total_ms += sweep.build_ms;
                    }
                    if let Some(path) = sweep.linked_artifact {
                        *artifact = path;
                        *package_linked = true;
                    }
                }
                Err(mut failed) => {
                    // The sweep dies at this count; the row must say which
                    // one, the way the run-loop failure paths do.
                    if case.target.threads.is_some() {
                        failed["thread_count"] = json!(threads);
                        failed["thread_counts"] = json!(case.target.threads);
                    }
                    *row = failed;
                    return;
                }
            }
        }
        let paths = Paths::for_case(suite, workspace, recipe, case_dir, source, artifact);
        // A linked package artifact is a binary, not a source file the recipe's
        // `run` command understands, so it runs through `package_run` when the
        // recipe provides one. A sweep determines this per count.
        let run_recipe = if *package_linked && !recipe.package_run.is_empty() {
            recipe.package_run.clone()
        } else {
            recipe.run.clone()
        };
        let file_output = match super::FileOutputs::prepare(case) {
            Ok(outputs) => outputs,
            Err(reason) => {
                row["reason"] = json!(reason);
                return;
            }
        };
        let mut command_recipe = run_recipe.clone();
        if let Some(threads) = threads
            && !thread_sweep
        {
            command_recipe.push("--threads".to_owned());
            command_recipe.push(threads.to_string());
        }
        command_recipe.extend(file_output.args(case));
        let run = run_command_with_error(
            &command_recipe,
            &paths,
            case_dir,
            case.stdin.as_ref(),
            case.timeout,
        );
        let (argv, mut output) = match run {
            Ok(item) => item,
            Err(error) => {
                record_run_error(case, error, row);
                if let Some(threads) = threads {
                    row["reason"] = json!(format!(
                        "thread count {threads}: {}",
                        row["reason"]
                            .as_str()
                            .unwrap_or("external target run failed")
                    ));
                    row["thread_count"] = json!(threads);
                }
                return;
            }
        };
        normalize_stdout_lines(&mut output, &recipe.stdout_lines);
        if let Some(threads) = threads {
            let runner_files = match super::FileOutputs::prepare(case) {
                Ok(files) => files,
                Err(reason) => {
                    row["reason"] = json!(format!("thread count {threads}: {reason}"));
                    row["thread_count"] = json!(threads);
                    return;
                }
            };
            let mut runner_args =
                super::runner_run_args_for_threads(case, runner_files.dir(), Some(threads));
            super::append_library_home_args(&mut runner_args, library_home);
            let mut runner = Command::new(faber);
            runner.args(&runner_args).current_dir(&case.dir);
            let runner_stdin = match stdin_stream(case.stdin.as_ref()) {
                Ok(stdin) => stdin,
                Err(error) => {
                    row["status"] = json!("fail");
                    row["reason"] = json!(format!(
                        "thread count {threads}: cannot read runner stdin fixture: {error}"
                    ));
                    row["thread_count"] = json!(threads);
                    return;
                }
            };
            let runner_output = match run_bounded(&mut runner, runner_stdin, case.timeout) {
                Ok(output) => output,
                Err(error) => {
                    row["status"] = json!("fail");
                    row["reason"] = json!(format!(
                        "thread count {threads}: runner reference failed: {}",
                        error.describe("CPU device")
                    ));
                    row["thread_count"] = json!(threads);
                    return;
                }
            };
            let mut runner_output = runner_output;
            normalize_stdout_lines(&mut runner_output, &recipe.stdout_lines);
            let (runner_status, runner_reason) = runner_files.judge(case, "pass", None);
            if runner_status != "pass" || super::thread_outputs_disagree(&runner_output, &output) {
                row["status"] = json!("fail");
                row["reason"] = json!(format!(
                    "thread count {threads} disagrees with runner{}",
                    runner_reason
                        .map(|reason| format!(": {reason}"))
                        .unwrap_or_default()
                ));
                row["thread_count"] = json!(threads);
                row["command"] = json!({"argv":argv,"cwd":case_dir});
                row["exit"] = json!(output.status.code());
                return;
            }
        }
        runs.push((threads, argv, output, file_output, run_emit_stderr));
    }
    row["timing_ms"]["run"] = json!(ms(running));
    let (first_threads, argv, output, file_output, first_emit_stderr) = &runs[0];
    let mut failure_threads = *first_threads;
    row["command"] = json!({"argv":argv,"cwd":case_dir});
    row["exit"] = json!(output.status.code());
    let comparing = Instant::now();
    let (mut status, mut reason, mut refusal) = judge_run_phase(case, output, first_emit_stderr);
    let (judged, judged_reason) = file_output.judge(case, status, reason);
    status = judged;
    reason = judged_reason;
    if let Some(threads) = first_threads
        && status != "pass"
    {
        reason = Some(format!(
            "thread count {threads}: {}",
            reason.unwrap_or_else(|| "run did not pass".to_owned())
        ));
    }
    for (threads, _, candidate, candidate_files, candidate_emit_stderr) in runs.iter().skip(1) {
        let Some(threads) = threads else { continue };
        if super::thread_outputs_disagree(output, candidate) {
            status = "fail";
            failure_threads = Some(*threads);
            reason = Some(format!(
                "thread count {threads} disagrees with thread count {}",
                first_threads.unwrap_or(0)
            ));
            break;
        }
        let (candidate_status, candidate_reason, candidate_refusal) =
            judge_run_phase(case, candidate, candidate_emit_stderr);
        let (candidate_status, candidate_reason) =
            candidate_files.judge(case, candidate_status, candidate_reason);
        if candidate_status != "pass" {
            status = candidate_status;
            refusal = candidate_refusal;
            failure_threads = Some(*threads);
            reason = Some(format!(
                "thread count {threads}: {}",
                candidate_reason.unwrap_or_else(|| "run did not pass".to_owned())
            ));
            break;
        }
    }
    row["status"] = json!(status);
    row["reason"] = json!(reason);
    super::stamp_refusal(row, refusal);
    if case.target.threads.is_some() {
        row["thread_count"] = json!(failure_threads);
        row["thread_counts"] = json!(case.target.threads);
    }
    lower_library_detour_with_probe(case, faber, row, true, None, library_home);
    row["timing_ms"]["compare"] = json!(ms(comparing));
}

/// Locale lookup base for corpus in-process compilation.
///
/// The corpus harness emits API-route targets in process, unlike the child
/// `faber emit` route that installs the product's reader packs. A release
/// `faber` may run where its build checkout no longer stands, so the default
/// config discovers no `locale/` root; without the embedded packs every case
/// declaring a frontmatter locale stops at `LOCALE003:no_root`. Use the same
/// base the emit command uses for those cases.
pub(super) fn corpus_locale_base() -> radix::module::driver::Config {
    crate::commands::emit::emit_locale_base()
}

fn corpus_locale_base_with_home(home: Option<&Path>) -> radix::module::driver::Config {
    let config = corpus_locale_base();
    match home {
        Some(home) => config.with_library_home(home.to_path_buf()),
        None => config,
    }
}

/// Compile one case through the in-process compiler API at `api_target`.
///
/// A `clif` file input that imports sibling modules compiles through the
/// package-MIR object emitter — the route `faber build -t clif` gives it —
/// because a lone-file object carries no linked sibling code and the imported
/// call would decline as CODEGEN001 `external definition call`. Every other
/// input uses the single-file route with the product locale lookup sources.
fn compile_api_emit(
    case: &Case,
    api_target: radix::module::Target,
    locale_base: &radix::module::driver::Config,
) -> radix::CompileResult {
    #[cfg(feature = "mir-clif")]
    if api_target == radix::module::Target::MirClif
        && faber_cli::package::use_package_compiler(api_target, &case.input, false)
    {
        return faber_cli::package::compile_clif_package_input(&case.input);
    }
    let input = [case.input.display().to_string()];
    let result = radix::services::compile_cli_input_with_locale_pack(
        &input,
        false,
        api_target,
        None,
        radix::module::codegen::OutputMode::Application,
        None,
        Some(locale_base),
    );
    retry_corpus_package_analysis(&input, api_target, locale_base, None, result)
}

/// Compile one case in process with a fixed host worker count baked in.
fn compile_api_emit_with_host_workers(
    case: &Case,
    api_target: radix::module::Target,
    locale_base: &radix::module::driver::Config,
    workers: radix::module::driver::HostWorkerCount,
) -> radix::CompileResult {
    let input = [case.input.display().to_string()];
    let result = radix::services::compile_cli_input_with_host_workers(
        &input,
        false,
        api_target,
        None,
        radix::module::codegen::OutputMode::Application,
        None,
        Some(locale_base),
        workers,
    );
    retry_corpus_package_analysis(&input, api_target, locale_base, Some(workers), result)
}

fn retry_corpus_package_analysis(
    input: &[String],
    target: radix::module::Target,
    locale_base: &radix::module::driver::Config,
    host_worker_count: Option<radix::module::driver::HostWorkerCount>,
    result: radix::CompileResult,
) -> radix::CompileResult {
    crate::commands::emit::retry_single_file_via_package_analysis_with_base(
        crate::commands::emit::PackageAnalysisRetry {
            input,
            target,
            output_mode: radix::module::codegen::OutputMode::Application,
            module_name: None,
            host_worker_count,
        },
        None,
        result,
        Some(locale_base),
    )
}

/// Render nonfatal compile diagnostics from an in-process API emission using the
/// plain format that the CLI emit/build routes print to stderr.
fn format_api_emit_stderr(case: &Case, diagnostics: &[radix::Diagnostic]) -> Vec<u8> {
    if diagnostics.is_empty() {
        return Vec::new();
    }
    let pack = faber_cli::package::load_locale_pack_for_input(&case.input, None)
        .ok()
        .flatten();
    let mut rendered = String::new();
    for diagnostic in diagnostics {
        let text = pack
            .as_ref()
            .and_then(|pack| {
                radix::module::diagnostics::render_plain_with_pack(diagnostic, pack).ok()
            })
            .unwrap_or_else(|| radix::module::diagnostics::render_plain(diagnostic));
        rendered.push_str(&text);
        rendered.push('\n');
    }
    rendered.into_bytes()
}

/// What one thread-sweep emit left behind: its timings, the emit command
/// record for the row, compile-phase stderr, and the linked artifact when the
/// emit was a package build that produced one.
struct SweptArtifact {
    emit_ms: f64,
    build_ms: f64,
    emit_record: Value,
    emit_stderr: Vec<u8>,
    linked_artifact: Option<PathBuf>,
}

/// Emit and rebuild one thread-sweep count for a package build.
///
/// `faber build --threads N` emits and links the package with the count baked
/// in, so each count gets its own artifact and the caller's run command needs
/// no flag. A linked binary replaces the recipe build; emitted source goes
/// through the same staging and recipe build as a single-file emit. A module
/// set cannot run under an executing recipe, so it fails the way the one-shot
/// package lane does.
#[allow(clippy::too_many_arguments)]
fn package_build_for_thread_count(
    case: &Case,
    target: &str,
    recipe: &SuiteTarget,
    faber: &Path,
    paths: &Paths<'_>,
    threads: u32,
    started: Instant,
    library_home: Option<&Path>,
) -> Result<SweptArtifact, Value> {
    let case_dir = paths.case_dir;
    let mut build_args = vec![
        faber.display().to_string(),
        "build".to_owned(),
        "-t".to_owned(),
        recipe.emit.as_deref().unwrap_or("").to_owned(),
        case.input.display().to_string(),
        "--out-dir".to_owned(),
        case_dir.display().to_string(),
        "--threads".to_owned(),
        threads.to_string(),
    ];
    super::append_library_home_args(&mut build_args, library_home);
    if recipe.release {
        build_args.push("--release".to_owned());
    }
    let emitting = Instant::now();
    let built = run_bounded(
        Command::new(faber)
            .args(&build_args[1..])
            .current_dir(case_dir),
        Stdio::null(),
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
            lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
            return Err(row);
        }
    };
    let printed = printed_artifact(&output)
        .map(|path| classify_package_product(path, recipe.extension.as_deref().unwrap_or("")));
    if !output.status.success() || !case.target.reject_tokens.is_empty() {
        let verdict = judge_phase(case, "build", &output);
        let mut row = judged_result(case, target, verdict, "build", Some(&build_args), started);
        row["exit"] = json!(output.status.code());
        row["timing_ms"]["emit"] = json!(emit_ms);
        lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
        return Err(row);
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
    let emit_record = json!({"argv":build_args,"cwd":case_dir});
    let mut linked_artifact = None;
    match product {
        Some(PackageProduct::Linked(path)) => {
            linked_artifact = Some(path);
        }
        Some(PackageProduct::Modules(_)) => {
            let mut row = result(
                case,
                target,
                "fail",
                "build",
                Some(
                    "package build produced a directory of modules, which an executing recipe cannot run"
                        .to_owned(),
                ),
                None,
                started,
            );
            row["emit_command"] = emit_record;
            row["timing_ms"]["emit"] = json!(emit_ms);
            return Err(row);
        }
        Some(PackageProduct::Source(_)) => {}
        Some(PackageProduct::Missing) | None => {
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
            lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
            return Err(row);
        }
    }
    let mut build_ms = 0.0;
    if linked_artifact.is_none() {
        let emitted_code = if target == "go" && !package_code.contains("func main()") {
            format!("{package_code}\nfunc main() {{}}\n")
        } else if target == "c" {
            c_check_only_library_entry(case, faber, &package_code, library_home)
        } else {
            package_code
        };
        if let Err(error) = prepare_files(recipe, paths, emitted_code.as_bytes()) {
            return Err(result(
                case,
                target,
                "fail",
                "setup",
                Some(error),
                None,
                started,
            ));
        }
        if !recipe.build.is_empty() {
            let building = Instant::now();
            let build = run_command(&recipe.build, paths, case_dir, None, case.setup_timeout());
            build_ms = ms(building);
            let (argv, output) = match build {
                Ok(item) => item,
                Err(reason) => {
                    let mut row =
                        result(case, target, "fail", "build", Some(reason), None, started);
                    row["emit_command"] = emit_record;
                    row["timing_ms"]["emit"] = json!(emit_ms);
                    row["timing_ms"]["build"] = json!(build_ms);
                    lower_library_detour_with_probe(
                        case,
                        faber,
                        &mut row,
                        true,
                        None,
                        library_home,
                    );
                    return Err(row);
                }
            };
            if !output.status.success() {
                let verdict = judge_phase(case, "build", &output);
                let mut row = judged_result(case, target, verdict, "build", Some(&argv), started);
                row["emit_command"] = emit_record;
                row["build_command"] = json!({"argv":argv,"cwd":case_dir});
                row["exit"] = json!(output.status.code());
                row["timing_ms"]["emit"] = json!(emit_ms);
                row["timing_ms"]["build"] = json!(build_ms);
                lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
                return Err(row);
            }
        }
    }
    Ok(SweptArtifact {
        emit_ms,
        build_ms,
        emit_record,
        emit_stderr: output.stderr,
        linked_artifact,
    })
}

/// Emit and rebuild one thread-sweep count for an emitted host target.
///
/// The count is fixed on the emit itself — `--threads N` on `faber emit` for
/// the CLI route, the in-process API compile for the API route — so the
/// artifact carries the worker policy and the caller's run command needs no
/// flag. The emitted source is staged in place and the recipe build reruns
/// before that run. `Ok` carries the emit/build timings and the emit command
/// record for the row; `Err` is a finished failure row.
#[allow(clippy::too_many_arguments)]
fn emit_build_for_thread_count(
    case: &Case,
    target: &str,
    recipe: &SuiteTarget,
    faber: &Path,
    paths: &Paths<'_>,
    threads: u32,
    started: Instant,
    library_home: Option<&Path>,
) -> Result<(f64, f64, Value, Vec<u8>), Value> {
    let case_dir = paths.case_dir;
    let workers = std::num::NonZeroU32::new(threads)
        .map(radix::module::driver::HostWorkerCount::Fixed)
        .unwrap_or(radix::module::driver::HostWorkerCount::RuntimeDefault);
    let (emitted_code, emit_stderr, emit_ms, emit_record) = match external_target(target) {
        Some(api_target) => {
            let emitting = Instant::now();
            let compilation = compile_api_emit_with_host_workers(
                case,
                api_target,
                &corpus_locale_base_with_home(library_home),
                workers,
            );
            let emit_ms = ms(emitting);
            let Some(output) = compilation.output else {
                let verdict = judge_api_emit_diagnostics_failure(case, &compilation.diagnostics);
                let mut row = judged_result(case, target, verdict, "emit", None, started);
                row["emit"] = json!({"api_target":api_target.as_str(),"input":case.input});
                row["timing_ms"]["emit"] = json!(emit_ms);
                lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
                return Err(row);
            };
            let code = radix::services::output_code(output);
            let emit_stderr = format_api_emit_stderr(case, &compilation.diagnostics);
            (
                code,
                emit_stderr,
                emit_ms,
                json!({"api_target":api_target.as_str(),"input":case.input}),
            )
        }
        None => {
            let mut emit_args = vec![
                faber.display().to_string(),
                "emit".to_owned(),
                "-t".to_owned(),
                recipe.emit.as_deref().unwrap_or("").to_owned(),
                "--threads".to_owned(),
                threads.to_string(),
                case.input.display().to_string(),
            ];
            super::append_library_home_args(&mut emit_args, library_home);
            let emitting = Instant::now();
            let emitted = run_bounded(
                Command::new(faber)
                    .args(&emit_args[1..])
                    .current_dir(case_dir),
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
                    lower_library_detour_with_probe(
                        case,
                        faber,
                        &mut row,
                        true,
                        None,
                        library_home,
                    );
                    return Err(row);
                }
            };
            if !output.status.success() {
                let verdict = judge_phase(case, "emit", &output);
                let mut row =
                    judged_result(case, target, verdict, "emit", Some(&emit_args), started);
                row["exit"] = json!(output.status.code());
                row["timing_ms"]["emit"] = json!(emit_ms);
                lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
                return Err(row);
            }
            let code = String::from_utf8_lossy(&output.stdout).into_owned();
            (
                code,
                output.stderr,
                emit_ms,
                json!({"argv":emit_args,"cwd":case_dir}),
            )
        }
    };
    let emitted_code = if target == "go" && !emitted_code.contains("func main()") {
        // Same entry rule as the single-emit lane: Go links no runnable
        // artifact from a package without `main`.
        format!("{emitted_code}\nfunc main() {{}}\n")
    } else if target == "c" {
        c_check_only_library_entry(case, faber, &emitted_code, library_home)
    } else {
        emitted_code
    };
    if let Err(error) = prepare_files(recipe, paths, emitted_code.as_bytes()) {
        return Err(result(
            case,
            target,
            "fail",
            "setup",
            Some(error),
            None,
            started,
        ));
    }
    if recipe.build.is_empty() {
        return Ok((emit_ms, 0.0, emit_record, emit_stderr));
    }
    let building = Instant::now();
    let build = run_command(&recipe.build, paths, case_dir, None, case.setup_timeout());
    let build_ms = ms(building);
    let (argv, output) = match build {
        Ok(item) => item,
        Err(reason) => {
            let mut row = result(case, target, "fail", "build", Some(reason), None, started);
            row["emit_command"] = emit_record;
            row["timing_ms"]["emit"] = json!(emit_ms);
            row["timing_ms"]["build"] = json!(build_ms);
            lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
            return Err(row);
        }
    };
    if !output.status.success() {
        let verdict = judge_phase(case, "build", &output);
        let mut row = judged_result(case, target, verdict, "build", Some(&argv), started);
        row["emit_command"] = emit_record;
        row["build_command"] = json!({"argv":argv,"cwd":case_dir});
        row["exit"] = json!(output.status.code());
        row["timing_ms"]["emit"] = json!(emit_ms);
        row["timing_ms"]["build"] = json!(build_ms);
        lower_library_detour_with_probe(case, faber, &mut row, true, None, library_home);
        return Err(row);
    }
    Ok((emit_ms, build_ms, emit_record, emit_stderr))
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
fn c_check_only_library_entry(
    case: &Case,
    faber: &Path,
    code: &str,
    library_home: Option<&Path>,
) -> String {
    if !is_check_only_library_candidate(case) {
        return code.to_owned();
    }
    let Some(adjusted) = replace_c_no_entry_main_with_empty(code) else {
        return code.to_owned();
    };
    let mut args = library_probe_run_args(case);
    super::append_library_home_args(&mut args, library_home);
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
/// Apply the library detour with a compiler probe already captured by the caller.
///
/// A lane that ran the input itself can pass that child's output as `probe`; the no-entry
/// diagnostic in it is the same compiler evidence the runner probe supplies, so no second
/// execution is needed. `None` runs the runner probe as before.
pub(super) fn lower_library_detour_with_probe(
    case: &Case,
    faber: &Path,
    row: &mut Value,
    allowed: bool,
    probe: Option<&Output>,
    library_home: Option<&Path>,
) {
    let should_probe = matches!(row["status"].as_str(), Some("fail" | "pass"));
    if !allowed || !should_probe || !is_check_only_library_candidate(case) {
        return;
    }
    let fallback;
    let probe_output = match probe {
        Some(output) => output,
        None => {
            let mut probe_args = library_probe_run_args(case);
            super::append_library_home_args(&mut probe_args, library_home);
            let mut command = Command::new(faber);
            command.args(&probe_args).current_dir(&case.dir);
            let Ok(output) = run_bounded(&mut command, Stdio::null(), case.timeout) else {
                return;
            };
            fallback = output;
            &fallback
        }
    };
    if !is_library_shaped(case, probe_output) {
        return;
    }

    let mut lower_args = runner_lower_args(case);
    super::append_library_home_args(&mut lower_args, library_home);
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
        if !output.status.success() {
            let (status, reason, refusal) = judge_phase(case, "build", &output);
            row["status"] = json!(status);
            row["reason"] = json!(reason);
            super::stamp_refusal(&mut row, refusal);
            row["exit"] = json!(output.status.code());
            row["build_command"] = json!(commands);
            return row;
        }
    }
    row["build_command"] = json!(commands);
    let (status, reason) = ("pass", Value::Null);
    row["status"] = json!(status);
    row["reason"] = reason;
    row
}

/// Map a corpus target name to the compiler target the in-process emit route
/// compiles for. Unmapped names — recipe targets without an in-process compiler
/// API emit route, including external emitter plugins such as `wasm` — return
/// `None`, and those cases take the `faber emit` child route, which accepts any
/// `-t` value the CLI supports. This mapping is routing only: a returned enum
/// value does not establish compiled-in backend availability or target support.
fn external_target(target: &str) -> Option<radix::module::Target> {
    use radix::module::Target;

    Some(match target {
        "go" => Target::HirGo,
        "ts" => Target::HirTypeScript,
        "swift" => Target::HirSwift,
        "clif" => Target::MirClif,
        "c" => Target::HirC,
        _ => return None,
    })
}

/// Judge compiler failure by the case diagnostic oracle or a named target capability.
fn judge_api_emit_failure(case: &Case, diagnostics: &str) -> super::Verdict {
    super::judge_compile_failure(case, diagnostics)
}

fn python_sibling_failure_result(
    case: &Case,
    target: &str,
    error: super::sibling::PythonStageError,
    started: Instant,
) -> serde_json::Value {
    use super::sibling::PythonStageError;
    let detail = match error {
        PythonStageError::Emit {
            detail,
            diagnostics,
        } => {
            if let Some(verdict) = judge_python_sibling_failure(case, &diagnostics) {
                return judged_result(case, target, verdict, "emit", None, started);
            }
            detail
        }
        PythonStageError::Setup(detail) => detail,
    };
    result(case, target, "fail", "setup", Some(detail), None, started)
}

/// Classify a Python sibling emit error the way an entry-module emit failure is classified.
///
/// `None` leaves an unrecognized compiler failure as a setup failure. A refused or passing
/// verdict is the entry-path judgment of the emitter diagnostics.
fn judge_python_sibling_failure(case: &Case, error: &str) -> Option<super::Verdict> {
    let verdict = judge_api_emit_failure(case, error);
    matches!(verdict.0, "refused" | "pass").then_some(verdict)
}

/// Classify the structured diagnostic selected by the ordinary corpus judge.
fn judge_api_emit_diagnostics_failure(
    case: &Case,
    diagnostics: &[radix::Diagnostic],
) -> super::Verdict {
    let summary = emit_diagnostic_summaries(diagnostics);
    let mut verdict = judge_api_emit_failure(case, &summary);
    // Preserve explicit reject oracles and refusals selected before this diagnostic.
    if verdict.2 == Some(super::RefusalClass::Never)
        && let Some(first) = super::diagnostics_error_first(diagnostics).next()
        && radix::module::diagnostics::swift_air_lane_not_yet(first)
        && verdict
            .1
            .as_deref()
            .is_some_and(|reason| reason.starts_with("E1667:"))
    {
        verdict.2 = Some(super::RefusalClass::NotYet);
    }
    verdict
}

/// A successful emit satisfies this phase unless the case requires rejection.
fn judge_api_emit_success(case: &Case) -> super::Verdict {
    super::judge_reject_diagnostics(case, true, "", "").unwrap_or(("pass", None, None))
}

/// Compare runtime output, or report a compile/build step without a target outcome pin.
pub(super) fn judge_phase(case: &Case, phase: &str, output: &Output) -> super::Verdict {
    if phase == "run" {
        return judge_run_phase(case, output, &[]);
    }
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    // A case whose own oracle names this refusal still judges the token it asked for; every
    // other case was stopped before its program or expected rejection could be observed.
    if let Some((name, class)) = super::named_capability_refusal(&diagnostics) {
        if !case
            .target
            .reject_tokens
            .iter()
            .any(|token| super::diagnostic_tokens_match(token, &name))
        {
            return (
                "refused",
                Some(format!("{phase} failed: {name}: {diagnostics}")),
                Some(class),
            );
        }
    }
    if let Some(judged) = super::judge_reject_tokens(case, output) {
        return judged;
    }
    if output.status.success() {
        return ("pass", None, None);
    }
    if phase == "emit" {
        super::judge_compile_failure(case, &diagnostics)
    } else {
        ("fail", Some(format!("{phase} failed: {diagnostics}")), None)
    }
}

fn judge_run_phase(case: &Case, output: &Output, emit_stderr: &[u8]) -> super::Verdict {
    if let Some(judged) = super::judge_reject_tokens(case, output) {
        return judged;
    }
    let (status, reason) = judge_run_output_with_emit_stderr(case, output, emit_stderr);
    (status, reason, None)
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
#[cfg(any(test, feature = "corpus-rust"))]
pub(super) fn judge_run_output(case: &Case, output: &Output) -> (&'static str, Option<String>) {
    judge_run_output_with_emit_stderr(case, output, &[])
}

/// Like [`judge_run_output`], while also letting compile-phase warning stderr
/// satisfy `stderr_contains` fragments. Exact `stderr` goldens and sanitizer
/// checks remain strictly scoped to the program's runtime stderr.
pub(super) fn judge_run_output_with_emit_stderr(
    case: &Case,
    output: &Output,
    emit_stderr: &[u8],
) -> (&'static str, Option<String>) {
    if super::sanitizer_report(&String::from_utf8_lossy(&output.stderr)) {
        return ("fail", Some("sanitizer report on stderr".to_owned()));
    }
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
        if case.implicit_library
            && expected.expects_clean_exit()
            && output.stdout.is_empty()
            && super::clif_jit::accepted_without_entry(output)
        {
            return ("pass", None);
        }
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
        if name == "stderr" && !expected.expects_clean_exit() {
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
    if !expected.stderr_contains.is_empty() {
        let runtime_stderr = String::from_utf8_lossy(&output.stderr);
        let emit_stderr = String::from_utf8_lossy(emit_stderr);
        if expected
            .stderr_contains
            .iter()
            .any(|fragment| !runtime_stderr.contains(fragment) && !emit_stderr.contains(fragment))
        {
            return ("fail", Some("stderr diagnostic mismatch".to_owned()));
        }
    }
    ("pass", None)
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

/// Build a row from a judge verdict, carrying a refused verdict's class onto it.
fn judged_result(
    case: &Case,
    target: &str,
    verdict: super::Verdict,
    phase: &str,
    argv: Option<&Vec<String>>,
    started: Instant,
) -> Value {
    let (status, reason, refusal) = verdict;
    let mut row = result(case, target, status, phase, reason, argv, started);
    super::stamp_refusal(&mut row, refusal);
    row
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
