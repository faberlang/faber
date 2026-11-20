//! Product orchestration for `faber test`: discovery, selection, MIR execution, and reporting.
//!
//! Available only with the binary's `runner` feature. The CLI supplies parsed options and a
//! package path or source file. The package layer resolves manifests, locales, device policy,
//! and analyzed HIR with its matching arenas and analysis side tables. Proba owns case inventory,
//! modifiers, and interpreter execution; this module chooses cases, passes validated MIR to
//! proba, records elapsed case-batch milliseconds, and renders text/JSON plus optional diagnostic
//! statistics. It never emits a Rust test crate or invokes Cargo as the test engine.
//!
//! Package analysis precedes selection. Focus is package-wide, while MIR linking is per selected
//! source unit's local import closure. Linked case identities must use the linker's function map;
//! single-file MIR retains source identities. List mode still analyzes input but never lowers or
//! executes cases. Case runs are serial; a CPU device session may dispatch kernels to workers.
//! Reference execution and CPU runs without that session use host-form kernels; `auto` refuses
//! kernels, and explicit Metal/CUDA selections are refused before any case executes.
//!
//! Input/configuration or package-analysis failure aborts the command with diagnostics. A unit
//! setup/link failure instead marks selected cases blocked (preserving source skips), allowing
//! unrelated units to run unless fail-fast is active. No selected cases is an error unless
//! explicitly allowed. Execution supplies captured output and may perform effects through the
//! runner/device host; this is not a sandbox and those effects are not rolled back. Reporting
//! writes stdout/stderr and optional statistics files. The command sets proba's process-global
//! environment selector when requested and terminates the process.
//!
//! `cli::TestArgs` and `commands/mod.rs` own argument parsing and dispatch. Continue in
//! `package::test_route` for source filtering/analysis, `radix::program::mir` for package
//! linking/validation, `proba` for per-attempt execution, and `test_stats` for statistics sinks.

use super::run_stats;
use super::test_stats::{self, TestStatsArtifact};
use crate::cli::{TestArgs, TestOutputFormat};
use faber_cli::exit_status;
use faber_cli::input_shape::locale_without_package_error;
use faber_cli::package;
use proba::{
    CaseKernels, CaseOutcome, CaseResult, ProbaCase, ProbaReport, TestSelection, format_summary,
    has_solum_cases, inventory_cases, run_proba_on_validated,
    run_proba_on_validated_with_function_ids, source_skip_reason,
};
use radix::module::driver::{Config, Session};
use radix::module::mir::RunnerKernelPolicy;
use radix::program::mir::DeviceSelection;
use radix::program::test_source_filter::TestSourceFilter;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

/// Normalized selection and execution policy shared by file and package routes.
///
/// Empty positive filter groups admit all cases; nonempty groups combine with AND, with OR inside
/// each group. Focus selection is applied separately before these predicates. The CLI supplies
/// validated timeouts and device settings; a plain `Default` is mainly useful to focused tests.
#[derive(Debug, Clone, Default)]
struct TestRunOptions {
    /// Positional and repeated positive queries combined with OR; empty imposes no query limit.
    filters: Vec<String>,
    /// Negative queries; any match excludes a case after the positive filters.
    skips: Vec<String>,
    /// Exact suite paths combined with OR; empty permits every suite.
    suites: Vec<String>,
    /// Exact source tags combined with OR; empty requires no tag.
    tags: Vec<String>,
    /// Optional exact source title restriction, independent of suite and query matching.
    name: Option<String>,
    /// Require whole title/display-path matches for unscoped queries instead of substrings.
    exact: bool,
    /// Inventory and report selection without MIR lowering or execution.
    list: bool,
    /// Stop execution after a failed or blocked case; unit failures produce a whole blocked report.
    fail_fast: bool,
    /// CLI `--test-timeout` wall-clock default (seconds) for cases without a
    /// per-test `timeout` / `temporis` modifier. `None` supplies no wall deadline, but proba's
    /// step guard still applies. The deadline is per repetition, not per whole command, and
    /// cooperative runner checks cannot interrupt blocking native/device calls.
    default_timeout_secs: Option<u64>,
    /// Arm the interpreter diagnostic meter for each executed case.
    collect_stats: bool,
    /// Whether the runner executes `@ kernel` functions. `Execute` under
    /// `--device interpreter` and `--device cpu` (host form); every other route
    /// refuses. A package's kernels under the CPU device session
    /// (`cpu_session`) are dispatched instead.
    kernel_policy: RunnerKernelPolicy,
    /// Dispatch a package's kernels through the CPU device session instead of using host form.
    /// Enabled only for a package route with `--device cpu` and compiled device-runtime support.
    cpu_session: bool,
    /// CPU device worker count: CLI `--threads` overrides manifest `[device] threads`.
    /// `None` delegates to the runtime default; only the CPU session consumes this value.
    cpu_workers: Option<std::num::NonZeroU32>,
    /// Expanded diagnostics by default, or the compact renderer requested by the CLI.
    diagnostic_mode: radix::services::DiagnosticMode,
    /// Optional diagnostic-language pack; `None` uses the renderer's default, not source locale.
    diagnostics_locale_pack: Option<radix::module::locale::LocalePack>,
}

/// Wall observations kept outside proba's execution report for both reporting formats and stats.
#[derive(Debug, Default)]
struct RunMetadata {
    /// Case-batch milliseconds keyed by `result_key`; missing entries render as zero. Listing and
    /// synthesized unit-block reports have no entries. Equal display keys overwrite earlier times.
    durations_ms: HashMap<String, u128>,
}

/// Resolve CLI policy, discover/select cases, execute or list them, then terminate the process.
///
/// The command passes clap-validated arguments, notably a positive default timeout when present.
/// A named source under a package normally takes package analysis unless `--no-package` selects
/// the bare file route. `--ignored`, statistics with `--list`, unsupported devices, and
/// manifestless directories are refused before execution. `--include-ignored` is passed to proba
/// only after this module's case filters; it does not restore cases removed by those predicates
/// or force source-skipped bodies to execute. A nonempty all-skipped report is successful; a
/// success exit therefore does not prove that any case body ran.
///
/// Reports precede optional statistics. Failed/blocked results exit nonzero; an empty selection
/// exits zero only with `--allow-no-tests`, regardless of the report's own success predicate.
/// Discovery, source, and configuration diagnostics select their shared exit-status classes;
/// statistics serialization/write failures replace the intended test status with an emission
/// failure status. This entry point never returns normally and may mutate proba's global named
/// environment selection.
///
/// # Panics
///
/// Standard reporting macros may panic on a failed output stream write. The package analysis
/// adapter can resume a worker panic, and device-dispatcher opening is outside proba's runner
/// unwind catcher; this entry point does not intercept either.
pub(super) fn cmd_test(args: &TestArgs) {
    crate::commands::validate_deny_codes(&args.deny);
    // Every test runs on the MIR interpreter until tests run on clif-jit, so executing them must
    // be asked for by name (operator rule, 2026-11-10: zero interpreter fallback). Listing runs
    // nothing.
    if !args.list {
        super::run::require_explicit_interpreter(
            args.device,
            &faber_cli::engine_route::HostFallback::Tests,
        );
    }
    if let Some(name) = args.only_in.as_deref() {
        proba::set_solum_in_environment(name);
    }
    if args.forbid_only {
        proba::set_forbid_solum(true);
    }
    // Package discovery requires absolute inputs; absolutizing here (same seam
    // as the package build/check/run routes) keeps `.`, relative, and absolute
    // paths resolving to one package root.
    let input_path = faber_cli::package::absolutize_path(&args.path);
    if let Some(message) = locale_without_package_error(
        args.locale.as_deref(),
        &[args.path.display().to_string()],
        false,
    ) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
    // Keep an explicit reader-locale missing path on the stable package
    // diagnostic identity instead of leaking the raw discovery I/O error.
    if args
        .locale
        .as_deref()
        .is_some_and(|locale| !locale.trim().is_empty())
        && !args.path.exists()
    {
        let diagnostic = package::missing_package_path_diagnostic(&args.path);
        faber_cli::postprocess::print_diagnostics(
            std::slice::from_ref(&diagnostic),
            if args.no_diagnostics {
                radix::services::DiagnosticMode::Normal
            } else {
                radix::services::DiagnosticMode::Diagnostics
            },
            None,
        );
        exit_status::exit_for_diagnostic(&diagnostic);
    }

    // `--device` > manifest `[device] device` > `auto`, the same precedence as
    // `faber run`. Reject unsupported explicit GPU selections before inventory or execution;
    // CPU session routing is decided only after the input's package shape is known.
    let selection = match package::resolve_device_selection(args.device, &input_path) {
        Ok(selection) => selection,
        Err(diag) => {
            eprintln!("error: {}", diag.message);
            exit_status::exit_for_diagnostic(&diag);
        }
    };
    if let Some(message) = gpu_selection_refusal(selection) {
        eprintln!("{message}");
        exit_status::exit_usage();
    }
    // Resolve worker counts before constructing a session so an inapplicable `--threads` is
    // rejected rather than silently ignored on a non-CPU route.
    let cpu_workers = match package::resolve_cpu_threads(args.threads, selection, &input_path) {
        Ok(workers) => workers,
        Err(diag) => {
            eprintln!("error: {}", diag.message);
            exit_status::exit_for_diagnostic(&diag);
        }
    };
    let input_route = package::test_input_route(&input_path, args.no_package);
    let cpu_session = cpu_session_route(selection, input_route);

    let mut filters = args.filter_flag.clone();
    if let Some(filter) = args.filter.clone() {
        filters.push(filter);
    }
    // --test-timeout 0 is rejected fail-closed at parse time (cli parser);
    // cmd_test never sees a zero default here.
    let mut options = TestRunOptions {
        filters,
        skips: args.skip.clone(),
        suites: args.suite.clone(),
        tags: args.tag.clone(),
        name: args.name.clone(),
        exact: args.exact,
        list: args.list,
        fail_fast: args.fail_fast,
        default_timeout_secs: args.test_timeout,
        collect_stats: args.stats || args.stats_file.is_some(),
        kernel_policy: selection.kernel_policy(),
        cpu_session,
        cpu_workers,
        diagnostic_mode: if args.no_diagnostics {
            radix::services::DiagnosticMode::Normal
        } else {
            radix::services::DiagnosticMode::Diagnostics
        },
        diagnostics_locale_pack: None,
    };

    // A named `.proba` argument is the source selection. `--include` on
    // the package root still selects by pattern; a file path does not
    // pull the rest of the package.
    let proba_filter = package::test_source_filter_for_input(
        &input_path,
        args.include.clone(),
        args.exclude.clone(),
    );

    // `--ignored` alone means “only source-skipped (omitte/futurum) cases” —
    // not yet supported as a positive suite; document via fail-closed message.
    if args.ignored {
        eprintln!(
            "error: --ignored is not supported on the MIR runner; use omitte/futurum cases with default run (they skip) or --include-ignored to list them"
        );
        exit_status::exit_usage();
    }

    let stats_requested = args.stats || args.stats_file.is_some();
    if stats_requested && args.list {
        eprintln!(
            "error: test statistics require executing cases; --list does not run the interpreter"
        );
        exit_status::exit_usage();
    }

    let warn_policy = radix::module::driver::WarnPolicy {
        deny_all_warnings: args.deny_warnings,
        deny_codes: args.deny.clone(),
    };

    // Execution does not emit the manifest's target, but analysis still needs its target policy.
    // Preserve the manifest selection (including its implicit FHIR default); only an input with no
    // manifest receives the executed-route FMIR default. A placeholder HIR target would wrongly
    // reject a package whose lane requires a MIR-backed target before it reaches the interpreter.
    let analysis_target =
        match package::executed_lane_analysis_target(&Config::default(), &input_path) {
            Ok(target) => target,
            Err(diag) => {
                eprintln!("error: {}", diag.message);
                exit_status::exit_for_diagnostic(&diag);
            }
        };
    let (config, diagnostics_locale_pack) = match package::config_with_locale(
        analysis_target,
        &input_path,
        args.locale.as_deref(),
        args.diagnostics_locale.as_deref(),
    ) {
        Ok((config, locale_pack)) => (config.with_warn_policy(warn_policy), locale_pack),
        Err(diag) => {
            eprintln!("error: {}", diag.message);
            exit_status::exit_for_diagnostic(&diag);
        }
    };
    options.diagnostics_locale_pack = diagnostics_locale_pack;
    // `interpreter` (and `cpu` outside the CPU session) lower `@ kernel`
    // functions as ordinary host functions; the runner policy in `options`
    // then executes them. The CPU session keeps device-form kernels: its
    // image is built from them.
    let config =
        if !cpu_session && matches!(selection, DeviceSelection::Cpu | DeviceSelection::Interpreter) {
            config.with_host_kernels()
        } else {
            config
        };

    let started = Instant::now();
    let (report, unmatched_include, metadata) = match input_route {
        package::TestInputRoute::SingleFile => {
            crate::commands::configure_embedded_library_fallback_if_needed(true);
            let (report, metadata) = run_single_file_with_options(
                &config,
                &input_path,
                &options,
                args.include_ignored,
                args.focused,
            );
            (report, false, metadata)
        }
        package::TestInputRoute::Package => match run_package_with_options(
            &config,
            &input_path,
            &options,
            proba_filter.as_ref(),
            args.include_ignored,
            args.focused,
        ) {
            Ok(run) => run,
            Err(failure) => {
                eprintln!("{failure}");
                std::process::exit(failure.status);
            }
        },
        package::TestInputRoute::ManifestLessDirectory => {
            eprintln!("error: {}", package::MANIFEST_LESS_TEST_MESSAGE);
            exit_status::exit_usage();
        }
    };

    if report.results.is_empty() {
        let detail = empty_run_detail(unmatched_include);
        let code = empty_run_exit_code(args.allow_no_tests);
        if code == 0 {
            eprintln!("warning: {detail}");
            print_report(&report, args.nocapture, args.format, &metadata, args.list);
            emit_test_stats_if_requested(args, &input_path, &report, &metadata, started, code);
        } else {
            eprintln!("error: {detail}");
        }
        std::process::exit(code);
    }

    print_report(&report, args.nocapture, args.format, &metadata, args.list);
    let code = i32::from(!report.success());
    emit_test_stats_if_requested(args, &input_path, &report, &metadata, started, code);
    std::process::exit(code);
}

/// Whether `faber test` runs a package's kernels on the CPU device session:
/// `--device cpu` over a package, in a build with the device runtime. A
/// single file outside a package keeps the reference route, as `faber run`
/// does. A build without the device runtime always returns false.
fn cpu_session_route(selection: DeviceSelection, route: package::TestInputRoute) -> bool {
    cfg!(feature = "device-runtime")
        && selection == DeviceSelection::Cpu
        && route == package::TestInputRoute::Package
}

/// The fail-closed message for a device selection `faber test` does not serve
/// (`metal` / `cuda` / `amd`), or `None` for `interpreter`, `cpu` and `auto`. This checks route policy,
/// not whether the host has a compatible device; CPU kernel dispatch is selected separately.
fn gpu_selection_refusal(selection: DeviceSelection) -> Option<String> {
    match selection {
        DeviceSelection::Interpreter | DeviceSelection::Cpu | DeviceSelection::Auto => None,
        DeviceSelection::Metal | DeviceSelection::Cuda | DeviceSelection::Amd => Some(
            "error: faber test runs cases on the MIR runner; `--device` accepts `interpreter` or `cpu` (kernels in host form) or `auto`; device dispatch of proba cases is a follow-on"
                .to_owned(),
        ),
    }
}

/// Emit diagnostic statistics after the regular report, without requiring discovery to succeed
/// a second time. Metadata lookup failure falls back to the input's stem and filename labels.
///
/// No request means no clock read, serialization, or output here. Requested sink failures print
/// an error and terminate through the shared run-statistics exit policy. The whole-run clock
/// includes report printing and this metadata lookup, but excludes artifact construction and
/// sink writes. It is independent of the sum of case-batch durations.
fn emit_test_stats_if_requested(
    args: &TestArgs,
    input: &Path,
    report: &ProbaReport,
    metadata: &RunMetadata,
    started: Instant,
    exit: i32,
) {
    if !args.stats && args.stats_file.is_none() {
        return;
    }
    let package = match run_stats::package_metadata(input) {
        Ok(package) => package,
        Err(_) => run_stats::PackageMetadata {
            name: input
                .file_stem()
                .and_then(|name| name.to_str())
                .unwrap_or("package")
                .to_owned(),
            entry: input
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("test")
                .to_owned(),
        },
    };
    let artifact = TestStatsArtifact::new(
        package,
        report,
        &metadata.durations_ms,
        elapsed_wall_ms(started),
        exit,
        result_key,
    );
    if let Err(error) = test_stats::emit(&artifact, args.stats, args.stats_file.as_ref()) {
        super::run_stats::exit_for_emit_error("test statistics", &error);
    }
}

/// Elapsed monotonic wall milliseconds, saturated to the artifact's `u64` carrier.
fn elapsed_wall_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Zero selected cases after discovery/filtering. `--include` that matched no
/// `*.proba` sources is a distinct error so inline `.fab` tests cannot silently
/// widen the run.
fn empty_run_detail(unmatched_include: bool) -> &'static str {
    if unmatched_include {
        "--include matched no *.proba sources"
    } else {
        "no proba cases discovered"
    }
}

/// Exit code for an empty report: nonzero unless `--allow-no-tests`.
fn empty_run_exit_code(allow_no_tests: bool) -> i32 {
    i32::from(!allow_no_tests)
}

/// True when `--include` was given and no analyzed unit is a `*.proba` file.
///
/// Include filters only `*.proba` at load; product `.fab` units stay in the
/// graph. A no-match include must not run those leftover inline tests.
fn unmatched_include_filter<I, P>(include: &[String], unit_paths: I) -> bool
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    !include.is_empty()
        && !unit_paths
            .into_iter()
            .any(|path| radix::program::source_files::is_proba_source_path(path.as_ref()))
}

/// Read one UTF-8 source, create its compiler session, and delegate inventory/execution.
///
/// Read failures print an input error and exit; frontend/lowering errors use the configured
/// diagnostic renderer and shared run-source exit classification. Successful reports return
/// without printing so the command can apply empty-selection and output policies uniformly.
fn run_single_file_with_options(
    config: &Config,
    path: &Path,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
) -> (ProbaReport, RunMetadata) {
    let source = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: could not read {}: {err}", path.display());
            exit_status::exit_no_input();
        }
    };
    let session = Session::new(config.clone());
    let name = path.display().to_string();
    match run_source_with_options(&session, &name, &source, options, include_ignored, focused) {
        Ok(result) => result,
        Err(error) => {
            print_run_error(
                &error,
                options.diagnostic_mode,
                options.diagnostics_locale_pack.as_ref(),
            );
            std::process::exit(crate::script::status_for_run_source_error(&error));
        }
    }
}

/// Analyze prepared source with coherent HIR/arenas, select cases, then list or lower and run.
///
/// Focus is explicit or triggered by any inventoried `solum` case, before other filters apply.
/// Listing and an empty selection return without MIR lowering. Execution lowers the entire
/// analyzed unit once and runs selected cases serially against its validated token; source case
/// IDs remain usable because this route does not perform package identity remapping. Lowering
/// is whole-unit, not just selected-body lowering: an unsupported unselected function can still
/// prevent execution once at least one case is selected.
///
/// Frontend and MIR errors are returned, not printed. Case failures, skips, and blocks are report
/// outcomes, not errors on this channel. Each proba call receives one case so fail-fast can stop
/// between cases; recorded wall time includes that call's setup, repeats, and capture overhead.
/// Output and meter snapshots describe only the last attempted repetition, unlike that duration.
fn run_source_with_options(
    session: &Session,
    name: &str,
    source: &str,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, RunMetadata), radix::module::mir::RunSourceError> {
    let analysis = radix::program::analyze_prepared_program_name(session, name, source)
        .map_err(radix::module::mir::RunSourceError::Frontend)?;
    let all_cases = inventory_cases(&analysis.hir, &analysis.interner);
    // Focus must see the full inventory: filtering away a marked case must not reactivate
    // unmarked cases. Proba later sees singleton batches and cannot recover this scope.
    let focused = focused || (!proba::forbid_solum() && has_solum_cases(&all_cases));
    let available = if focused {
        focused_cases(&all_cases)
    } else {
        all_cases
    };
    let cases: Vec<_> = available
        .iter()
        .filter(|case| case_matches_options(Path::new(name), case, options))
        .cloned()
        .collect();
    if options.list {
        return Ok((list_report(Path::new(name), &cases), RunMetadata::default()));
    }
    if cases.is_empty() {
        return Ok((ProbaReport::default(), RunMetadata::default()));
    }

    let lowered = radix::module::mir::lower_analyzed_unit(
        analysis.application_view(),
        radix::module::mir::MirLoweringOptions {
            kernel_lowering: session.config.kernel_lowering,
            ..Default::default()
        },
    )
    .map_err(radix::module::mir::RunSourceError::Mir)?;
    let mut report = ProbaReport::default();
    let mut metadata = RunMetadata::default();
    for case in cases {
        let started = Instant::now();
        let one = run_proba_on_validated(
            &lowered.validated,
            std::slice::from_ref(&case),
            &TestSelection::default(),
            None,
            false,
            include_ignored,
            options.default_timeout_secs,
            options.collect_stats,
            options.kernel_policy,
        );
        let elapsed = started.elapsed().as_millis();
        let stop = record_case_results(&mut report, &mut metadata, one, Path::new(name), elapsed);
        if options.fail_fast && stop {
            break;
        }
    }
    Ok((report, metadata))
}

/// Absorb one executed case batch: stamp the unit path on every result, note
/// per-case durations, and extend `report`. Returns the `fail_fast` stop
/// signal: true when the batch holds a failure or block. Every result in the batch receives the
/// same elapsed wall milliseconds; callers currently pass one selected case per batch. Existing
/// durations with the same display key are replaced, and result order is preserved.
fn record_case_results(
    report: &mut ProbaReport,
    metadata: &mut RunMetadata,
    mut one: ProbaReport,
    unit_path: &Path,
    elapsed_ms: u128,
) -> bool {
    for result in &mut one.results {
        result.unit_path = unit_path.to_path_buf();
        metadata.durations_ms.insert(result_key(result), elapsed_ms);
    }
    let stop = one.results.iter().any(result_is_failure);
    report.results.extend(one.results);
    stop
}

/// Recognize the resolved focus modifier without consulting names or diagnostic locale.
fn is_solum_case(case: &ProbaCase) -> bool {
    case.modifiers
        .iter()
        .any(|modifier| matches!(modifier, proba::ProbaModifierView::Solum))
}

/// Retain only source-focused cases in inventory order; a requested focus with no marks is empty.
fn focused_cases(cases: &[ProbaCase]) -> Vec<ProbaCase> {
    cases
        .iter()
        .filter(|case| is_solum_case(case))
        .cloned()
        .collect()
}

/// Analyze the package once, establish package-wide focus, then list or run its test units.
///
/// Source filters restrict loaded proba files; ordinary product sources remain available for
/// imports. An unmatched positive include returns an empty report with the tuple's boolean set,
/// preventing leftover inline tests from widening the run. Otherwise that boolean is false.
///
/// Package-analysis errors abort with rendered diagnostics/status. Per-unit setup/link errors
/// print diagnostics and synthesize blocked results, preserving source skips, so unrelated units
/// can continue. Fail-fast stops between cases on successful setup, or after a blocked-unit batch.
/// The returned metadata includes only proba calls actually made, not synthesized blocked rows.
fn run_package_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    proba_filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
    let package = match package::analyze_package_for_tests(config, input, proba_filter) {
        Ok(package) => package,
        Err(diagnostics) => {
            return Err(package_analysis_failure(
                &diagnostics,
                options.diagnostic_mode,
                options.diagnostics_locale_pack.as_ref(),
            ));
        }
    };
    if package
        .diagnostics
        .iter()
        .any(radix::module::diagnostics::Diagnostic::is_error)
    {
        return Err(package_analysis_failure(
            &package.diagnostics,
            options.diagnostic_mode,
            options.diagnostics_locale_pack.as_ref(),
        ));
    }

    let unmatched_include = proba_filter.is_some_and(|filter| {
        unmatched_include_filter(
            &filter.include,
            package.nodes.values().map(|unit| &unit.path),
        )
    });
    if unmatched_include {
        return Ok((ProbaReport::default(), true, RunMetadata::default()));
    }

    let mut test_units = Vec::new();
    for unit in package.nodes.values() {
        let cases = inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
        if !cases.is_empty() {
            test_units.push((unit.path.clone(), cases));
        }
    }
    // Package-wide focus is decided before per-unit selection or lowering. A source filter can
    // remove a file before inventory, but a case query cannot narrow the scope of focus.
    let focused = focused
        || (!proba::forbid_solum() && test_units.iter().any(|(_, cases)| has_solum_cases(cases)));
    if options.list {
        let mut report = ProbaReport::default();
        for (unit_path, all_cases) in test_units {
            let available = if focused {
                focused_cases(&all_cases)
            } else {
                all_cases
            };
            let selected: Vec<_> = available
                .iter()
                .filter(|case| case_matches_options(&unit_path, case, options))
                .cloned()
                .collect();
            report
                .results
                .extend(list_report(&unit_path, &selected).results);
        }
        return Ok((report, false, RunMetadata::default()));
    }

    let mut metadata = RunMetadata::default();
    let mut combined = ProbaReport::default();
    for (unit_path, cases) in test_units {
        match run_package_test_unit_with_options(
            config,
            input,
            &package,
            &unit_path,
            options,
            include_ignored,
            focused,
            &mut metadata,
        ) {
            Ok(report) => {
                let stop = report.results.iter().any(result_is_failure);
                combined.results.extend(report.results);
                if options.fail_fast && stop {
                    break;
                }
            }
            Err(failure) => {
                let (diagnostics, what) = match failure {
                    UnitFailure::Setup(diagnostics) => (diagnostics, "test unit setup failed"),
                    UnitFailure::Link(diagnostics) => (diagnostics, "package MIR test link failed"),
                };
                faber_cli::postprocess::print_diagnostics(
                    &diagnostics,
                    options.diagnostic_mode,
                    options.diagnostics_locale_pack.as_ref(),
                );
                eprintln!("error: {what} for {}", unit_path.display());
                let report = blocked_unit_report_with_options(
                    &unit_path,
                    &cases,
                    options,
                    focused,
                    &unit_link_block_reason(&diagnostics),
                );
                let stop = report.results.iter().any(result_is_failure);
                combined.results.extend(report.results);
                if options.fail_fast && stop {
                    break;
                }
            }
        }
    }
    Ok((combined, false, metadata))
}

/// Why one test unit could not run: it could not be scoped out of the
/// package analysis, or the MIR link/lowering of its closure failed.
enum UnitFailure {
    /// The requested unit was missing from the graph or its scoped local import closure.
    Setup(Vec<radix::module::diagnostics::Diagnostic>),
    /// Linking, lowering, or validation of the scoped test package returned diagnostics.
    Link(Vec<radix::module::diagnostics::Diagnostic>),
}

/// Isolate, link, and run one test unit of an already-analyzed package.
///
/// The package is analyzed once for the whole run, so local imports still
/// resolve. The MIR linker only receives a copy of this unit's local import
/// closure, so an unrelated unit's unsupported lowering cannot fail this run. Frontend errors
/// anywhere in the package have already been checked by the caller; this is lowering isolation,
/// not permission to ignore invalid source in another unit.
///
/// `unit_path` must identify an analyzed node; absence is a setup error. Selected source
/// definitions and their unit path seed the test scope. Proba receives the linker's remapped
/// function-ID table, never a guessed conversion of the original HIR IDs. No selected cases
/// returns an empty report without linking. Execution appends per-case wall time to `metadata`.
///
/// CPU sessions retain device-form kernels and open a case dispatcher only when kernels are
/// declared; otherwise the runner policy suffices. The dispatcher opener runs once per attempted
/// body, including repetitions, not once per unit: proba resets execution state between attempts.
/// Opening is included in case wall time but occurs before proba installs the runner deadline.
/// Link/lower failures are returned for the caller to turn into blocked results; runtime outcomes
/// remain in the returned report.
fn run_package_test_unit_with_options(
    config: &Config,
    input: &Path,
    analyzed: &radix::program::analyze::AnalyzedProgram,
    unit_path: &Path,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
    metadata: &mut RunMetadata,
) -> Result<ProbaReport, UnitFailure> {
    let Some((root_id, _)) = analyzed.node_by_path(unit_path) else {
        return Err(UnitFailure::Setup(vec![
            radix::module::diagnostics::Diagnostic::error(format!(
                "test unit is not part of the analyzed package: {}",
                unit_path.display()
            ))
            .with_file(unit_path.display().to_string()),
        ]));
    };
    let root_id = root_id.clone();
    let package = analyzed.scoped_to_closure(&root_id);

    let Some(unit) = package.nodes.get(&root_id) else {
        return Err(UnitFailure::Setup(vec![
            radix::module::diagnostics::Diagnostic::error(format!(
                "test unit was not retained in its local package closure: {}",
                unit_path.display()
            ))
            .with_file(unit_path.display().to_string()),
        ]));
    };
    let all_cases = inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
    let available = if focused {
        focused_cases(&all_cases)
    } else {
        all_cases.clone()
    };
    let cases: Vec<_> = available
        .iter()
        .filter(|case| case_matches_options(unit_path, case, options))
        .cloned()
        .collect();
    if cases.is_empty() {
        return Ok(ProbaReport::default());
    }

    // A source definition ID is module-local. Keep the unit path with it through test scoping;
    // the linker supplies the corresponding MIR identity after merging the import closure.
    let functions = cases
        .iter()
        .map(|case| (unit.path.clone(), case.def_id))
        .collect();
    let scope = radix::program::mir::TestPackageScope::for_program(&package, functions);

    let mut run_cases = |validated: &radix::module::mir::ValidatedMir<'_>,
                         function_ids: &radix::program::mir::TestFunctionIds,
                         kernels: CaseKernels<'_>| {
        let mut report = ProbaReport::default();
        for case in &cases {
            let started = Instant::now();
            let one = run_proba_on_validated_with_function_ids(
                validated,
                unit_path,
                std::slice::from_ref(case),
                function_ids,
                &TestSelection::default(),
                None,
                false,
                include_ignored,
                options.default_timeout_secs,
                options.collect_stats,
                kernels,
            );
            let elapsed = started.elapsed().as_millis();
            let stop = record_case_results(&mut report, metadata, one, unit_path, elapsed);
            if options.fail_fast && stop {
                break;
            }
        }
        report
    };

    #[cfg(feature = "device-runtime")]
    if options.cpu_session {
        use faber_cli::package::mir::cpu_proba;
        return cpu_proba::with_linked_test_package_lowered_mir(
            package,
            &scope,
            config,
            |lowered, function_ids| {
                if !cpu_proba::declares_kernels(lowered) {
                    return run_cases(
                        &lowered.validated,
                        function_ids,
                        CaseKernels::Runner(options.kernel_policy),
                    );
                }
                let open = || {
                    cpu_proba::open_case_dispatcher(input, lowered, options.cpu_workers).map_err(
                        |diagnostics| {
                            diagnostics
                                .iter()
                                .map(|diagnostic| diagnostic.message.clone())
                                .collect::<Vec<_>>()
                                .join("; ")
                        },
                    )
                };
                run_cases(
                    &lowered.validated,
                    function_ids,
                    CaseKernels::Dispatch(&open),
                )
            },
        )
        .map_err(UnitFailure::Link);
    }

    package::mir::with_linked_test_package_mir(
        package,
        &scope,
        config,
        |validated, function_ids| {
            run_cases(
                validated,
                function_ids,
                CaseKernels::Runner(options.kernel_policy),
            )
        },
    )
    .map_err(UnitFailure::Link)
}

/// Represent a unit setup/link failure for the same focused, filtered selection as execution.
///
/// Source-skipped cases remain skipped; all other selected cases become blocked with the unit
/// path appended to the reason. No captured output, meter snapshot, or duration is fabricated,
/// and no case is executed. This fallback does not interpret other execution-time modifiers.
fn blocked_unit_report_with_options(
    unit_path: &Path,
    cases: &[ProbaCase],
    options: &TestRunOptions,
    focused: bool,
    reason: &str,
) -> ProbaReport {
    let available = if focused {
        focused_cases(cases)
    } else {
        cases.to_vec()
    };
    let mut report = ProbaReport::default();
    for case in available {
        if !case_matches_options(unit_path, &case, options) {
            continue;
        }
        if let Some(skip_reason) = source_skip_reason(&case) {
            report.results.push(CaseResult {
                unit_path: unit_path.to_path_buf(),
                name: case.name,
                suite_path: case.suite_path,
                outcome: CaseOutcome::Skipped {
                    reason: skip_reason,
                },
                stdout: Vec::new(),
                stderr: Vec::new(),
                stats: None,
            });
            continue;
        }
        report.results.push(CaseResult {
            unit_path: unit_path.to_path_buf(),
            name: case.name,
            suite_path: case.suite_path,
            outcome: CaseOutcome::Blocked {
                reason: format!("{reason} ({})", unit_path.display()),
            },
            stdout: Vec::new(),
            stderr: Vec::new(),
            stats: None,
        });
    }
    report
}

/// Apply exact name/suite/tag constraints, then positive query OR and negative query exclusion.
///
/// Nonempty groups must all match; empty groups impose no restriction. Focus, source skips,
/// timeouts, and file-loading patterns are deliberately outside this predicate.
fn case_matches_options(unit_path: &Path, case: &ProbaCase, options: &TestRunOptions) -> bool {
    if let Some(name) = options.name.as_deref()
        && case.name != name
    {
        return false;
    }
    if !options.suites.is_empty() && !options.suites.iter().any(|suite| suite == &case.suite_path) {
        return false;
    }
    if !options.tags.is_empty()
        && !options.tags.iter().any(|tag| {
            case.modifiers.iter().any(
                |modifier| matches!(modifier, proba::ProbaModifierView::Tag(value) if value == tag),
            )
        })
    {
        return false;
    }

    let filters_match = options.filters.is_empty()
        || options
            .filters
            .iter()
            .any(|filter| case_query_matches(filter, unit_path, case, options.exact));
    if !filters_match {
        return false;
    }
    !options
        .skips
        .iter()
        .any(|skip| case_query_matches(skip, unit_path, case, options.exact))
}

/// Match a query against title or `suite/name`, optionally restricted by a file prefix.
///
/// A `file::case` query requires nonempty components and an exact case title or display path,
/// regardless of `exact`. Unscoped queries use equality with `exact`, substring matching without
/// it. File matching accepts a normalized full path or path-component suffix, not a glob.
fn case_query_matches(query: &str, unit_path: &Path, case: &ProbaCase, exact: bool) -> bool {
    if let Some((file, case_query)) = query.split_once("::") {
        if file.is_empty() || case_query.is_empty() {
            return false;
        }
        return path_query_matches(file, unit_path)
            && (case_display_path(case) == case_query || case.name == case_query);
    }
    let display = case_display_path(case);
    if exact {
        display == query || case.name == query
    } else {
        display.contains(query) || case.name.contains(query)
    }
}

/// Source case label used by queries: bare title for a root case, otherwise `suite/name`.
fn case_display_path(case: &ProbaCase) -> String {
    if case.suite_path.is_empty() {
        case.name.clone()
    } else {
        format!("{}/{}", case.suite_path, case.name)
    }
}

/// Match `/`-normalized full paths or a suffix beginning at a path-component boundary.
///
/// This is lexical matching with lossy UTF-8, not canonicalization: `..`, symlinks, and letter
/// case are not resolved. An input basename can therefore match more than one package unit.
fn path_query_matches(query: &str, path: &Path) -> bool {
    let query = query.replace('\\', "/");
    let path = path.to_string_lossy().replace('\\', "/");
    path == query || path.ends_with(&format!("/{query}"))
}

/// Display key shared by duration lookup, report paths, and statistics construction.
///
/// The unit path disambiguates equal titles in different sources; no escaping or uniqueness
/// validation is performed on authored titles or path strings.
fn result_key(result: &CaseResult) -> String {
    format!("{}::{}", result.unit_path.display(), result.display_path())
}

/// Failed and blocked outcomes trigger fail-fast; source/runtime skips do not.
fn result_is_failure(result: &CaseResult) -> bool {
    matches!(
        result.outcome,
        CaseOutcome::Failed { .. } | CaseOutcome::Blocked { .. }
    )
}

/// Build inventory-only results in selection order without running cases or reading a clock.
///
/// Internally these use skipped outcomes with a listing reason and no observations. Renderers
/// use the separate list flag to print paths or `listed` status rather than execution results.
fn list_report(unit_path: &Path, cases: &[ProbaCase]) -> ProbaReport {
    ProbaReport {
        results: cases
            .iter()
            .map(|case| CaseResult {
                unit_path: unit_path.to_path_buf(),
                name: case.name.clone(),
                suite_path: case.suite_path.clone(),
                outcome: CaseOutcome::Skipped {
                    reason: "listed; not executed".to_owned(),
                },
                stdout: Vec::new(),
                stderr: Vec::new(),
                stats: None,
            })
            .collect(),
    }
}

/// Render the selected report in its existing order, using zero for missing wall durations.
///
/// Text listings contain only paths. Execution reports replay failed-case output regardless of
/// `nocapture`; successful-case output is replayed only when requested, after execution rather
/// than streamed live. Block/skip rows print reasons but do not replay output. JSON delegates to
/// its own renderer and does not replay captured output even with `nocapture`.
fn print_report(
    report: &ProbaReport,
    nocapture: bool,
    format: TestOutputFormat,
    metadata: &RunMetadata,
    list: bool,
) {
    if format == TestOutputFormat::Json {
        print_json_report(report, metadata, list);
        return;
    }
    for result in &report.results {
        let path = result_key(result);
        let duration = metadata.durations_ms.get(&path).copied().unwrap_or(0);
        if list {
            println!("{path}");
            continue;
        }
        match &result.outcome {
            CaseOutcome::Passed => {
                println!("ok   {path} ({duration} ms)");
                if nocapture {
                    replay_output(result);
                }
            }
            CaseOutcome::Failed { message } => {
                // Always show failure detail so CI can name the case.
                println!("FAIL {path} ({duration} ms)");
                replay_output(result);
                eprintln!("  {message}");
            }
            CaseOutcome::Blocked { reason } => {
                println!("block {path} ({duration} ms)");
                eprintln!("  {reason}");
            }
            CaseOutcome::Skipped { reason } => {
                println!("skip {path} ({reason}; {duration} ms)");
            }
        }
    }
    if !list {
        println!("{}", format_summary(report));
    }
}

/// Unit-link failure reason: name the blocking MIR gap from diagnostics when
/// present, otherwise the generic link/lower fallback.
fn unit_link_block_reason(diagnostics: &[radix::module::diagnostics::Diagnostic]) -> String {
    blocking_gap_from_diagnostics(diagnostics)
        .unwrap_or_else(|| "unit failed to link/lower for runner proba execution".to_owned())
}

/// First error message containing a recognized MIR-gap phrase, or `None` for generic failures.
///
/// This is a prose-based reporting heuristic, not a structured compiler diagnostic identity.
fn blocking_gap_from_diagnostics(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
) -> Option<String> {
    diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| diagnostic.message.as_str())
        .find(|message| is_named_mir_gap(message))
        .map(str::to_owned)
}

/// Recognized lowering/validation phrases used to prefer a specific blocking explanation.
fn is_named_mir_gap(message: &str) -> bool {
    message.contains("unsupported MIR lowering")
        || message.contains("faberscript unsupported:")
        || message.contains("missing type information for MIR lowering")
        || message.contains("invalid MIR:")
}

/// Normalize a blocking explanation for census grouping by stripping a trailing unit-path-like
/// suffix and known diagnostic prefixes. This is a text heuristic, not a stable diagnostic code;
/// unrecognized wording remains its own group.
fn blocking_gap(reason: &str) -> String {
    classify_blocking_gap(strip_trailing_unit_path(reason))
}

/// Remove the final ` (...)` suffix, assuming it is the path added to a synthesized block.
///
/// This does not parse or verify a path, so a naturally parenthesized reason is trimmed too.
fn strip_trailing_unit_path(reason: &str) -> &str {
    if let Some(start) = reason.rfind(" (")
        && reason.ends_with(')')
    {
        return reason[..start].trim();
    }
    reason.trim()
}

/// Collapse recognized lowering/validation message prefixes and broad missing-fact cases.
/// Unrecognized messages are retained after trimming; no diagnostic catalog lookup occurs.
fn classify_blocking_gap(reason: &str) -> String {
    if let Some(rest) = reason.strip_prefix("unsupported MIR lowering: ") {
        return rest.trim().to_owned();
    }
    if let Some(rest) = reason.strip_prefix("MIR lowering failed: unsupported MIR lowering: ") {
        return rest.trim().to_owned();
    }
    if let Some(rest) = reason.strip_prefix("invalid MIR: ") {
        return rest.trim().to_owned();
    }
    if reason.starts_with("faberscript unsupported:") {
        return reason.trim().to_owned();
    }
    if reason.contains("missing type information for MIR lowering") {
        return "missing type information for MIR lowering".to_owned();
    }
    if reason.contains("no lowered MIR function") {
        return "no lowered MIR function".to_owned();
    }
    if reason.contains("unit failed to link/lower") {
        return "unit failed to link/lower".to_owned();
    }
    reason.trim().to_owned()
}

/// Construct the ordinary JSON test report, distinct from the diagnostic statistics artifact.
///
/// Cases retain report order. List mode labels every row `listed` and clears gap/census details,
/// but counts and `success` still use the underlying synthetic skipped outcomes. Missing case
/// durations are zero; reasons remain null for passed cases. Empty-run exit policy is applied
/// by the command, not by this report's `success` field.
fn json_report_value(
    report: &ProbaReport,
    metadata: &RunMetadata,
    list: bool,
) -> serde_json::Value {
    let cases: Vec<_> = report
        .results
        .iter()
        .map(|result| {
            let (status, reason, gap) = match &result.outcome {
                CaseOutcome::Passed => ("passed", None, None),
                CaseOutcome::Failed { message } => ("failed", Some(message.as_str()), None),
                CaseOutcome::Blocked { reason } => {
                    ("blocked", Some(reason.as_str()), Some(blocking_gap(reason)))
                }
                CaseOutcome::Skipped { reason } => ("skipped", Some(reason.as_str()), None),
            };
            serde_json::json!({
                "path": result_key(result),
                "unit": result.unit_path,
                "name": result.name,
                "suite": result.suite_path,
                "status": if list { "listed" } else { status },
                "duration_ms": metadata.durations_ms.get(&result_key(result)).copied().unwrap_or(0),
                "reason": reason,
                "gap": if list { None } else { gap },
            })
        })
        .collect();
    serde_json::json!({
        "success": report.success(),
        "passed": report.passed(),
        "failed": report.failed(),
        "blocked": report.blocked(),
        "skipped": report.skipped(),
        "cases": cases,
        "census": json_census_value(report, list),
    })
}

/// Build blocked-case detail in report order and gap groups in lexical gap order.
///
/// Each group's case keys are sorted without deduplication. Listing returns empty census arrays
/// because no lowering/execution gap was observed.
fn json_census_value(report: &ProbaReport, list: bool) -> serde_json::Value {
    if list {
        return serde_json::json!({
            "blocked": [],
            "gaps": [],
        });
    }
    let blocked: Vec<_> = report
        .results
        .iter()
        .filter_map(|result| match &result.outcome {
            CaseOutcome::Blocked { reason } => Some(serde_json::json!({
                "path": result_key(result),
                "unit": result.unit_path,
                "name": result.name,
                "suite": result.suite_path,
                "gap": blocking_gap(reason),
                "reason": reason,
            })),
            _ => None,
        })
        .collect();
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for item in &blocked {
        let Some(gap) = item.get("gap").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(path) = item.get("path").and_then(serde_json::Value::as_str) else {
            continue;
        };
        grouped
            .entry(gap.to_owned())
            .or_default()
            .push(path.to_owned());
    }
    let gaps: Vec<_> = grouped
        .into_iter()
        .map(|(gap, mut cases)| {
            cases.sort();
            serde_json::json!({
                "gap": gap,
                "count": cases.len(),
                "cases": cases,
            })
        })
        .collect();
    serde_json::json!({
        "blocked": blocked,
        "gaps": gaps,
    })
}

/// Pretty-print one ordinary JSON report to stdout; serialization failure exits as software error.
fn print_json_report(report: &ProbaReport, metadata: &RunMetadata, list: bool) {
    match serde_json::to_string_pretty(&json_report_value(report, metadata, list)) {
        Ok(json) => println!("{json}"),
        Err(error) => {
            eprintln!("failed to serialize test report: {error}");
            exit_status::exit_software();
        }
    }
}

/// Replay captured stdout entries, then stderr entries; cross-stream interleaving is lost.
/// Each entry gains a newline, including unfinished raw stdout fragments, so replay is not a
/// byte-for-byte recording of the original streams.
fn replay_output(result: &CaseResult) {
    for line in &result.stdout {
        println!("{line}");
    }
    for line in &result.stderr {
        eprintln!("{line}");
    }
}

/// Rendered package-analysis failure returned to the command rather than exiting in helpers.
///
/// The exit status follows diagnostic classification, not a hard-coded source-error status.
#[derive(Debug)]
struct PackageAnalysisFailure {
    /// Diagnostics (if any) followed by the package-analysis summary, ready for stderr.
    rendered: String,
    /// Shared compile-failure status derived from the original diagnostic list.
    status: i32,
}

impl std::fmt::Display for PackageAnalysisFailure {
    /// Write the stored diagnostic text without printing or choosing process policy.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.rendered)
    }
}

/// Pair rendered diagnostics and a summary with their shared compile-failure exit status.
/// Empty diagnostics still yield a summary; this helper does not print or terminate the process.
fn package_analysis_failure(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) -> PackageAnalysisFailure {
    let rendered =
        render_package_analysis_diagnostics(diagnostics, diagnostic_mode, diagnostics_locale_pack);
    let message = if rendered.is_empty() {
        "error: package analysis failed".to_owned()
    } else {
        format!("{rendered}\nerror: package analysis failed")
    };
    PackageAnalysisFailure {
        rendered: message,
        status: exit_status::status_for_compile_failure(diagnostics),
    }
}

/// Render package-analysis diagnostics using the configured message mode and optional pack.
///
/// Expanded mode preserves all diagnostics, with a rendering error converted to text. Compact
/// mode collapses repeated warning codes into one counted line at the first occurrence, while
/// retaining uncoded warnings and all other severities in input order. No output is written.
fn render_package_analysis_diagnostics(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) -> String {
    if diagnostic_mode == radix::services::DiagnosticMode::Diagnostics {
        return match diagnostics_locale_pack {
            Some(pack) => {
                radix::module::diagnostics::render_expanded_diagnostics_with_pack(diagnostics, pack)
                    .unwrap_or_else(|error| format!("error: failed to render diagnostics: {error}"))
            }
            None => radix::module::diagnostics::render_expanded_diagnostics(diagnostics),
        };
    }
    let mut warning_counts = HashMap::<&str, usize>::new();
    for diag in diagnostics {
        if diag.severity == radix::module::diagnostics::Severity::Warning
            && let Some(code) = diag.code
        {
            *warning_counts.entry(code).or_insert(0) += 1;
        }
    }

    let mut emitted_warning_codes = HashSet::<&str>::new();
    let mut lines = Vec::new();
    for diag in diagnostics {
        if diag.severity == radix::module::diagnostics::Severity::Warning
            && let Some(code) = diag.code
            && warning_counts.get(code).copied().unwrap_or(0) > 1
        {
            if emitted_warning_codes.insert(code) {
                let count = warning_counts[code];
                lines.push(format!("warning[{code}]: {count} occurrences"));
            }
            continue;
        }
        lines.push(radix::module::diagnostics::render_plain(diag));
    }
    lines.join("\n")
}

/// Print single-source frontend diagnostics with locale policy; MIR/stepper errors use their
/// stored messages. Exit classification is deliberately left to the caller.
fn print_run_error(
    error: &radix::module::mir::RunSourceError,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    match error {
        radix::module::mir::RunSourceError::Frontend(diagnostics) => {
            faber_cli::postprocess::print_diagnostics(
                diagnostics,
                diagnostic_mode,
                diagnostics_locale_pack,
            );
        }
        radix::module::mir::RunSourceError::Mir(errors) => {
            for error in errors {
                eprintln!("error: {}", error.message);
            }
        }
        radix::module::mir::RunSourceError::Stepper(errors) => {
            for error in errors {
                eprintln!("error: {}", error.message);
            }
        }
    }
}

#[cfg(test)]
#[path = "test_test.rs"]
mod tests;

#[cfg(test)]
#[path = "test_selection_test.rs"]
mod test_selection_tests;
