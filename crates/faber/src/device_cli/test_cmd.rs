#![allow(dead_code)]
//! Product orchestration for `faber test`: discovery, selection, JIT execution, and reporting.
//!
//! Available with the binary's `run` feature. The CLI supplies parsed options and a package path
//! or source file. The package layer resolves manifests, locales, device policy, and analyzed HIR
//! with its matching arenas and analysis side tables. Proba owns case inventory, modifiers, and
//! verdict planning; this module chooses cases, lowers them to validated MIR, runs each case on
//! the Cranelift JIT in its own process (`package::clif_cases`), records elapsed case-batch
//! milliseconds, and renders text/JSON. No case ever runs on the MIR interpreter. It never emits a
//! Rust test crate or invokes Cargo as the test engine.
//!
//! Package analysis precedes selection. Focus is package-wide, while MIR linking is per selected
//! source unit's local import closure. Linked case identities must use the linker's function map;
//! single-file MIR retains source identities. List mode still analyzes input but never lowers or
//! executes cases. Case runs are serial. `--device cpu` dispatches each case's kernels through a
//! CPU device session, as `faber run --device cpu` does; `auto` opens none, so a case that reaches
//! a kernel is refused by name. Explicit Metal/CUDA/AMD selections and `--device interpreter` are
//! refused before any case executes.
//!
//! Input/configuration or package-analysis failure aborts the command with diagnostics. A unit
//! setup/link failure instead marks selected cases blocked (preserving source skips), allowing
//! unrelated units to run unless fail-fast is active. No selected cases is an error unless
//! explicitly allowed. Execution captures each case's output and may perform effects through the
//! program itself; this is not a sandbox and those effects are not rolled back. A case the JIT
//! declines is blocked by name, never passed. Reporting writes stdout/stderr. The command sets
//! proba's process-global environment selector when requested and terminates the process.
//!
//! `cli::TestArgs` and `commands/mod.rs` own argument parsing and dispatch. Continue in
//! `package::test_route` for source filtering/analysis, `radix::program::mir` for package
//! linking/validation, `proba` for per-attempt planning, and `package::clif_cases` for execution.

use crate::cli_surface::TestArgs;
use crate::device_cli::clif_device::{CaseDeviceSession, UnitJitPlan};
use crate::exit_status;
use crate::input_shape::locale_without_package_error;
use crate::package;
use crate::package::{ForkAttemptSpec, JitCaseExecutor, run_attempts_parallel};
use proba::{
    Attempt, AttemptVerdict, CaseOutcome, CaseResult, CaseRunOptions, PlannedCase, ProbaReport,
    TestCase, TestSelection, finish_attempt, format_summary, has_solum_cases, inventory_cases,
    inventory_parsed_cases, plan_case, run_proba_cases, source_skip_reason,
};
use radix::module::driver::{Config, Session};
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
pub struct TestRunOptions {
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
    /// Force package-wide discovery (`--package`) even when `input` is a single source file.
    package_wide: bool,
    /// Stop execution after a failed or blocked case; unit failures produce a whole blocked report.
    fail_fast: bool,
    /// CLI `--test-timeout` wall-clock default (seconds) for cases without a
    /// per-test `temporis` modifier. `None` supplies no wall deadline. The deadline is per
    /// repetition, not per whole command, and an overrun case's process is killed.
    default_timeout_secs: Option<u64>,
    /// Maximum concurrent forked child processes per test unit (`>= 1`).
    jobs: usize,
    /// Dispatch kernels through a CPU device session; enabled by `--device cpu`. Without it a case
    /// that reaches a kernel is refused by name.
    cpu_session: bool,
    /// CPU device worker count: CLI `--threads` overrides manifest `[device] threads`.
    /// `None` delegates to the runtime default; only the CPU session consumes this value.
    cpu_workers: Option<std::num::NonZeroU32>,
    /// CPU device logical partition count: CLI `--partitions`; `None` defaults to 1.
    cpu_partitions: Option<std::num::NonZeroU32>,
    /// Expanded diagnostics by default, or the compact renderer requested by the CLI.
    diagnostic_mode: radix::services::DiagnosticMode,
    /// Optional diagnostic-language pack; `None` uses the renderer's default, not source locale.
    diagnostics_locale_pack: Option<radix::module::locale::LocalePack>,
}

/// Wall observations kept outside proba's execution report for both reporting formats and stats.
#[derive(Debug, Default)]
pub struct RunMetadata {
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
pub fn cmd_test(args: &TestArgs) {
    crate::device_cli::validate_diagnostic_args(&args.diagnostics);
    if let Some(name) = args.only_in.as_deref() {
        proba::set_solum_in_environment(name);
    }
    if args.forbid_only {
        proba::set_forbid_solum(true);
    }
    // Package discovery requires absolute inputs; absolutizing here (same seam
    // as the package build/check/run routes) keeps `.`, relative, and absolute
    // paths resolving to one package root.
    let input_path = crate::package::absolutize_path(&args.path);
    if let Some(message) = locale_without_package_error(
        args.source.locale.as_deref(),
        &[args.path.display().to_string()],
        false,
    ) {
        eprintln!("error: {message}");
        exit_status::exit_usage();
    }
    // Keep an explicit reader-locale missing path on the stable package
    // diagnostic identity instead of leaking the raw discovery I/O error.
    if args
        .source
        .locale
        .as_deref()
        .is_some_and(|locale| !locale.trim().is_empty())
        && !args.path.exists()
    {
        let diagnostic = package::missing_package_path_diagnostic(&args.path);
        crate::postprocess::print_diagnostics(
            std::slice::from_ref(&diagnostic),
            if args.diagnostics.no_diagnostics {
                radix::services::DiagnosticMode::Normal
            } else {
                radix::services::DiagnosticMode::Diagnostics
            },
            None,
        );
        exit_status::exit_for_diagnostic(&diagnostic);
    }

    // `--device` > manifest `[device] device` > `cpu`, the same precedence as
    // `faber run`. Under `--no-package`, skip manifest discovery and resolve only
    // from CLI flags so a nearby manifest cannot override single-file testing.
    let selection = if args.routing.no_package {
        args.device
            .map_or(DeviceSelection::Cpu, package::DeviceChoice::selection)
    } else {
        match package::resolve_device_selection(args.device, &input_path) {
            Ok(selection) => selection,
            Err(diag) => {
                eprintln!("error: {}", diag.message);
                exit_status::exit_for_diagnostic(&diag);
            }
        }
    };
    if let Some(message) = device_selection_refusal(selection) {
        eprintln!("{message}");
        exit_status::exit_usage();
    }
    // Resolve worker counts before constructing a session so an inapplicable `--threads` is
    // rejected rather than silently ignored on a non-CPU route.
    let cpu_workers = if args.routing.no_package {
        if let Some(threads) = args.threads {
            if selection != DeviceSelection::Cpu {
                eprintln!("error: `--threads` requires `--device cpu`");
                exit_status::exit_usage();
            }
            std::num::NonZeroU32::new(threads)
        } else {
            None
        }
    } else {
        match package::resolve_cpu_threads(args.threads, selection, &input_path) {
            Ok(workers) => workers,
            Err(diag) => {
                eprintln!("error: {}", diag.message);
                exit_status::exit_for_diagnostic(&diag);
            }
        }
    };
    if let Some(message) = partition_selection_refusal(args.partitions, selection) {
        eprintln!("{message}");
        exit_status::exit_usage();
    }
    let cpu_partitions = args.partitions.and_then(std::num::NonZeroU32::new);
    if args.routing.no_package
        && (input_path.is_dir()
            || input_path
                .file_name()
                .is_some_and(|name| name == "faber.toml")
            || !package::has_test_source_extension(&input_path))
    {
        eprintln!(
            "error: `test --no-package` requires a single `.fab` or `.proba` source file, not a directory or manifest"
        );
        exit_status::exit_usage();
    }
    let input_route = if args.routing.package {
        package::TestInputRoute::Package
    } else if args.routing.no_package {
        package::TestInputRoute::SingleFile
    } else {
        package::test_input_route(&input_path, false)
    };
    let available_cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let jobs = args
        .jobs
        .unwrap_or_else(|| default_test_jobs_for_cpus(available_cpus));
    let cpu_workers = if selection == DeviceSelection::Cpu {
        resolve_parallel_cpu_workers(cpu_workers, jobs, available_cpus)
    } else {
        cpu_workers
    };
    let cpu_session = selection == DeviceSelection::Cpu;

    let mut filters = args.filter_flag.clone();
    if let Some(filter) = args.filter.clone() {
        filters.push(filter);
    }
    // --test-timeout 0 and --jobs 0 are rejected fail-closed at parse time (cli parser).
    let mut options = TestRunOptions {
        filters,
        skips: args.skip.clone(),
        suites: args.suite.clone(),
        tags: args.tag.clone(),
        name: args.name.clone(),
        exact: args.exact,
        list: args.list,
        package_wide: args.routing.package,
        fail_fast: args.fail_fast,
        default_timeout_secs: args.test_timeout,
        jobs,
        cpu_session,
        cpu_workers,
        cpu_partitions,
        diagnostic_mode: if args.diagnostics.no_diagnostics {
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

    let cli_policy = args.diagnostics.diagnostic_policy();
    let diagnostic_policy = if args.routing.no_package {
        cli_policy
    } else {
        match package::resolve_diagnostic_policy(&cli_policy, &input_path) {
            Ok(policy) => policy,
            Err(diag) => {
                eprintln!("error: {}", diag.message);
                exit_status::exit_for_diagnostic(&diag);
            }
        }
    };

    // Execution does not emit the manifest's target, but analysis still needs its target policy.
    // Preserve the manifest selection (including its implicit FHIR default); only an input with no
    // manifest receives the executed-route MIR default. A placeholder HIR target would wrongly
    // reject a package whose lane requires a MIR-backed target before it reaches the interpreter.
    let analysis_target = if args.routing.no_package {
        radix::module::codegen::Target::MirClif
    } else {
        match package::executed_lane_analysis_target(&package::product_locale_base(), &input_path) {
            Ok(target) => target,
            Err(diag) => {
                eprintln!("error: {}", diag.message);
                exit_status::exit_for_diagnostic(&diag);
            }
        }
    };
    let (config, diagnostics_locale_pack) = if args.routing.no_package {
        let (config, diag_pack) = match package::no_package_config_with_locale(
            analysis_target,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
        ) {
            Ok(resolved) => resolved,
            Err(diag) => {
                eprintln!("error: {}", diag.message);
                exit_status::exit_for_diagnostic(&diag);
            }
        };
        let kernel = package::KernelPolicy {
            device_mode: args.kernel.device_mode.to_compiler(),
            safe: args.kernel.safe,
            deterministic: args.kernel.deterministic,
            providers: args
                .kernel
                .providers
                .map(crate::cli_surface::Providers::choice),
        };
        (
            kernel.apply(config.with_diagnostic_policy(diagnostic_policy), None),
            diag_pack,
        )
    } else {
        match package::config_with_locale(
            analysis_target,
            &input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
        ) {
            Ok((config, locale_pack)) => (
                args.kernel.apply_to_config(
                    config.with_diagnostic_policy(diagnostic_policy),
                    &input_path,
                ),
                locale_pack,
            ),
            Err(diag) => {
                eprintln!("error: {}", diag.message);
                exit_status::exit_for_diagnostic(&diag);
            }
        }
    };
    options.diagnostics_locale_pack = diagnostics_locale_pack;
    let (report, unmatched_include, metadata) = match input_route {
        package::TestInputRoute::SingleFile => {
            crate::library::configure_embedded_library_home_if_unset();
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
                exit_status::exit_with(failure.status);
            }
        },
        package::TestInputRoute::ManifestLessDirectory => {
            eprintln!("error: {}", package::MANIFEST_LESS_TEST_MESSAGE);
            exit_status::exit_usage();
        }
    };

    if report.results.is_empty() {
        let detail = empty_run_detail(
            unmatched_include,
            options.diagnostics_locale_pack.as_ref(),
            config.locale_pack.as_ref(),
        );
        let code = empty_run_exit_code(args.allow_no_tests);
        if code == 0 {
            eprintln!("warning: {detail}");
            print_report(&report, args.nocapture, args.json, &metadata, args.list);
        } else {
            eprintln!("error: {detail}");
        }
        exit_status::exit_with(code);
    }

    print_report(&report, args.nocapture, args.json, &metadata, args.list);
    exit_status::exit_with(i32::from(!report.success()));
}

/// Refuse `--partitions` when `faber test` is not running on `--device cpu`.
pub(crate) fn partition_selection_refusal(
    partitions: Option<u32>,
    selection: DeviceSelection,
) -> Option<String> {
    if partitions.is_some() && selection != DeviceSelection::Cpu {
        Some("error: `faber test --partitions` is valid only with `--device cpu`".to_owned())
    } else {
        None
    }
}

/// The fail-closed message for a device selection `faber test` does not serve, or `None` for
/// `cpu` (a CPU device session per case). This checks route policy, not whether the host has a compatible device.
fn device_selection_refusal(selection: DeviceSelection) -> Option<String> {
    match selection {
        DeviceSelection::Cpu => None,
        DeviceSelection::Auto => Some(
            "error: `--device auto` is retired; `faber test` defaults to `--device cpu`".to_owned(),
        ),
        DeviceSelection::Interpreter => Some(
            "error: faber test runs cases on the Cranelift JIT and never on the MIR interpreter; `--device` accepts `cpu`"
                .to_owned(),
        ),
        DeviceSelection::Metal | DeviceSelection::Cuda | DeviceSelection::Amd => Some(
            "error: faber test runs cases on the Cranelift JIT; `--device` accepts `cpu`; device dispatch of proba cases is a follow-on"
                .to_owned(),
        ),
    }
}

/// Zero selected cases after discovery/filtering. `--include` that matched no
/// `*.proba` sources is a distinct error so inline `.fab` tests cannot silently
/// widen the run.
fn empty_run_detail(
    unmatched_include: bool,
    message_pack: Option<&radix::module::locale::LocalePack>,
    source_pack: Option<&radix::module::locale::LocalePack>,
) -> String {
    if unmatched_include {
        "--include matched no *.proba sources".to_owned()
    } else {
        let keyword =
            |pack: Option<&radix::module::locale::LocalePack>, key: &str, fallback: &str| {
                pack.and_then(|p| p.keywords.get(key))
                    .map_or_else(|| fallback.to_owned(), |binding| binding.canonical.clone())
            };
        let noun = keyword(
            message_pack,
            radix::lexer::KeywordId::Proba.canonical_key(),
            "test",
        );
        let test = keyword(
            source_pack,
            radix::lexer::KeywordId::Proba.canonical_key(),
            "test",
        );
        let assert = keyword(
            source_pack,
            radix::lexer::KeywordId::Adfirma.canonical_key(),
            "assert",
        );
        let fallback = format!(
            "no {noun} cases discovered\n  hint: write {test} \"name\" {{ {assert} ... }}\n  hint: test files are discovered in src/*.proba"
        );
        let diagnostic = radix::diagnostics::Diagnostic::from_id(
            radix::diagnostics::DiagnosticId::NoTestCasesDiscovered,
            "no test cases discovered",
        )
        .with_arg("case", noun)
        .with_arg("test", test)
        .with_arg("assertion", assert)
        .with_arg("discovery", "src/*.proba");
        message_pack
            .and_then(|pack| pack.render_diagnostic_text(&diagnostic).ok().flatten())
            .map_or(fallback, |text| match text.help {
                Some(help) => format!("{}\n{help}", text.message),
                None => text.message,
            })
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

/// Why a single-source run stopped before any case executed.
#[derive(Debug)]
enum SourceRunError {
    /// Source preparation or semantic analysis failed.
    Frontend(Vec<radix::module::diagnostics::Diagnostic>),
    /// Whole-unit MIR lowering or validation failed.
    Mir(Vec<String>),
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
    if let Err(err) = std::fs::read_to_string(path) {
        eprintln!("error: could not read {}: {err}", path.display());
        exit_status::exit_no_input();
    }
    match run_no_package_file_with_options(config, path, options, include_ignored, focused) {
        Ok(result) => result,
        Err(failure) => {
            eprintln!("{failure}");
            crate::exit_status::exit_with(failure.status);
        }
    }
}

/// List or execute one standalone `--no-package` file (including any `+++ faber test` section)
/// via a manifest-less single-file spec without discovering or reading any `faber.toml`.
pub(super) fn run_no_package_file_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, RunMetadata), PackageAnalysisFailure> {
    if options.list {
        let inventory = match package::discover_no_package_tests_parse_only(config, input) {
            Ok(inventory) => inventory,
            Err(diagnostics) => {
                return Err(package_analysis_failure(
                    &diagnostics,
                    options.diagnostic_mode,
                    options.diagnostics_locale_pack.as_ref(),
                ));
            }
        };
        let (report, _, metadata) =
            collect_listed_inventory_report(&inventory, options, None, focused);
        return Ok((report, metadata));
    }
    let package = match package::analyze_no_package_for_tests(config, input) {
        Ok(package) => package,
        Err(diagnostics) => {
            return Err(package_analysis_failure(
                &diagnostics,
                options.diagnostic_mode,
                options.diagnostics_locale_pack.as_ref(),
            ));
        }
    };
    let (report, _, metadata) = run_analyzed_package_with_options(
        config,
        input,
        package,
        radix::program::analyze::TestDiscoveryScope::SingleFile,
        options,
        None,
        include_ignored,
        focused,
    )?;
    Ok((report, metadata))
}

/// Analyze prepared source with coherent HIR/arenas, select cases, then list or lower and run.
///
/// Focus is explicit or triggered by any inventoried `solum` case, before other filters apply.
/// Listing and an empty selection return without MIR lowering. Execution lowers selected test
/// bodies and the analyzed unit's ordinary functions once, then runs selected cases serially
/// against its validated token; source case IDs remain usable because this route does not perform
/// package identity remapping. All bodies are type checked before test selection.
///
/// Frontend and MIR errors are returned, not printed. Case failures, skips, and blocks are report
/// outcomes, not errors on this channel. Each proba call receives one case so fail-fast can stop
/// between cases; recorded wall time includes that call's setup, repeats, and capture overhead.
/// Output and meter snapshots describe only the last attempted repetition, unlike that duration.
fn single_source_list_locale_loader(
    path: &Path,
    locale: Option<&str>,
) -> Result<Option<radix::module::locale::LocalePack>, Box<radix::module::diagnostics::Diagnostic>>
{
    if path.is_file() {
        package::load_locale_pack_for_input(path, locale)
    } else if let Some(locale) = locale {
        package::embedded_conversion_locale_pack(locale.trim()).map(Some)
    } else {
        Ok(None)
    }
}

/// Merge a non-file in-memory document's program body and `+++ faber test` section into one source.
/// Real files never use this fallback; they go through `run_no_package_file_with_options`.
fn merge_in_memory_test_section(source: &str) -> Option<String> {
    let split = radix::module::driver::split_frontmatter(source).ok()?;
    let test = split.test?;
    let mut merged = String::new();
    if let Some(toml) = split.frontmatter_text {
        merged.push_str("+++ toml\n");
        merged.push_str(toml);
        if !toml.ends_with('\n') {
            merged.push('\n');
        }
        merged.push_str("\n+++ faber\n");
    }
    if !split.body.is_empty() {
        merged.push_str(split.body);
        if !split.body.ends_with('\n') {
            merged.push('\n');
        }
        merged.push('\n');
    }
    merged.push_str(test.content);
    if !test.content.ends_with('\n') {
        merged.push('\n');
    }
    Some(merged)
}

fn run_source_with_options(
    session: &Session,
    name: &str,
    source: &str,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, RunMetadata), SourceRunError> {
    if options.list {
        let path = Path::new(name);
        let mut units = Vec::new();
        if let Ok(peeled) = radix::module::driver::peel_raw_source(name, source)
            && peeled.test.is_some()
        {
            let mut diagnostics = Vec::new();
            let unit_path = radix::program::test_sections::test_section_unit_path(path);
            if let Some(unit) = radix::program::source_files::load_package_test_section(
                &unit_path,
                path,
                source,
                None,
                &session.config,
                single_source_list_locale_loader,
                &mut diagnostics,
            ) {
                units.push((unit_path, unit));
            }
            radix::program::analyze::apply_remaining_diagnostic_policy(
                &mut diagnostics,
                &session.config.diagnostic_policy,
            );
            if diagnostics
                .iter()
                .any(radix::module::diagnostics::Diagnostic::is_error)
            {
                return Err(SourceRunError::Frontend(diagnostics));
            }
            if peeled.has_program {
                let loaded = radix::program::test_list::parse_single_source_for_test_list(
                    &session.config,
                    name,
                    source,
                    single_source_list_locale_loader,
                )
                .map_err(SourceRunError::Frontend)?;
                units.push((path.to_path_buf(), loaded));
            }
        } else {
            let loaded = radix::program::test_list::parse_single_source_for_test_list(
                &session.config,
                name,
                source,
                single_source_list_locale_loader,
            )
            .map_err(SourceRunError::Frontend)?;
            units.push((path.to_path_buf(), loaded));
        }
        let mut test_units = Vec::new();
        for (unit_path, loaded) in &units {
            let cases = inventory_parsed_cases(&loaded.program, &loaded.interner);
            if !cases.is_empty() {
                test_units.push((unit_path.clone(), cases));
            }
        }
        let focused = focused
            || (!proba::forbid_solum()
                && test_units.iter().any(|(_, cases)| has_solum_cases(cases)));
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
        return Ok((report, RunMetadata::default()));
    }

    let merged_source = merge_in_memory_test_section(source);
    let effective_source = merged_source.as_deref().unwrap_or(source);
    let mut analysis =
        radix::program::analyze_prepared_program_name(session, name, effective_source)
            .map_err(SourceRunError::Frontend)?;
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
    if cases.is_empty() {
        return Ok((ProbaReport::default(), RunMetadata::default()));
    }

    analysis.hir.items.retain(|item| {
        !matches!(&item.kind, radix::module::hir::HirItemKind::Function(function) if function.test.is_some())
            || cases.iter().any(|case| case.def_id == item.def_id)
    });
    radix::module::mir::prepare_mir_lowering_interner(&mut analysis.interner);
    let lowered = radix::module::mir::lower_analyzed_unit(
        analysis.application_view(),
        radix::module::mir::MirLoweringOptions {
            kernel_lowering: session.config.kernel_lowering,
            ..Default::default()
        },
    )
    .map_err(|errors| {
        SourceRunError::Mir(errors.into_iter().map(|error| error.message).collect())
    })?;
    let Some(interner) = lowered.validated.validation().interner.as_interner() else {
        return Err(SourceRunError::Mir(vec![
            "test lowering produced no interner context".to_owned(),
        ]));
    };
    let validated = &lowered.validated;
    let session = if options.cpu_session {
        CaseDeviceSession::Cpu {
            input: Path::new(name),
            lowered: &lowered,
            workers: options.cpu_workers,
            deterministic_kernels: session.config.deterministic_kernels,
            providers_none: session.config.providers_none,
            partitions: options.cpu_partitions.unwrap_or(std::num::NonZeroU32::MIN),
        }
    } else {
        CaseDeviceSession::Absent
    };
    // Single-module MIR keeps each function's original source definition.
    let mut metadata = RunMetadata::default();
    let report = run_unit_cases_with_shared_jit(
        Path::new(name),
        &cases,
        options,
        include_ignored,
        validated,
        interner,
        &session,
        |case| {
            validated
                .program()
                .functions
                .iter()
                .find(|function| function.source == Some(case.def_id))
                .map(|function| function.id)
        },
        &mut metadata,
    );
    Ok((report, metadata))
}

/// Bounded default test concurrency from host logical CPU count: `min(4, max(1, cpus / 2))`.
/// Keeps copy-on-write forked workers productive without oversubscribing cores or memory;
/// callers can override in either direction via `-j` / `--jobs`.
fn default_test_jobs_for_cpus(available_cpus: usize) -> usize {
    (available_cpus / 2).clamp(1, 4)
}

/// Scale per-child CPU device workers when running multiple test processes concurrently, unless
/// the user or package manifest explicitly specified `--threads` / `[device] threads`.
fn resolve_parallel_cpu_workers(
    explicit_workers: Option<std::num::NonZeroU32>,
    jobs: usize,
    available_cpus: usize,
) -> Option<std::num::NonZeroU32> {
    if explicit_workers.is_some() || jobs <= 1 {
        return explicit_workers;
    }
    let per_job = (available_cpus / jobs.saturating_mul(2)).max(1);
    let capped = u32::try_from(per_job).unwrap_or(u32::MAX);
    std::num::NonZeroU32::new(capped)
}

/// Prepare a shared pre-fork [`UnitJitPlan`] for the runnable cases in one unit, execute them
/// (serially or concurrently across `-j` forked children), and release all JIT memory mappings
/// once every child has been reaped.
#[allow(clippy::too_many_arguments)]
fn run_unit_cases_with_shared_jit<F>(
    unit_path: &Path,
    cases: &[TestCase],
    options: &TestRunOptions,
    include_ignored: bool,
    validated: &radix::module::mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    session: &CaseDeviceSession<'_, '_>,
    function_for: F,
    metadata: &mut RunMetadata,
) -> ProbaReport
where
    F: Fn(&TestCase) -> Option<radix::module::mir::MirFunctionId>,
{
    let case_opts = case_run_options(options, include_ignored);
    let has_focused = has_solum_cases(cases);
    let mut planned_runs = Vec::new();
    for case in cases {
        if let Some(PlannedCase::Run { repeats, .. }) =
            plan_case(unit_path, case, &case_opts, has_focused)
            && let Some(function) = function_for(case)
        {
            let attempts = usize::try_from(repeats).unwrap_or(usize::MAX).max(1);
            planned_runs.push((function, attempts));
        }
    }
    let plan = UnitJitPlan::prepare(validated, interner, session, &planned_runs);
    let report = execute_unit_cases(
        unit_path,
        cases,
        options,
        include_ignored,
        function_for,
        |function| plan.run_test_case(validated, interner, function, session),
        metadata,
    );
    // SAFETY: `execute_unit_cases` waits for and reaps every forked child before returning, so no
    // process or entry pointer can invoke code inside `plan` after this point.
    unsafe { plan.free_memory() };
    report
}

/// Execute `cases` for one unit serially (`jobs <= 1`) or across up to `jobs` concurrent forked
/// children while keeping the parent single-threaded and preserving deterministic report order.
fn execute_unit_cases<F, C>(
    unit_path: &Path,
    cases: &[TestCase],
    options: &TestRunOptions,
    include_ignored: bool,
    function_for: F,
    child: C,
    metadata: &mut RunMetadata,
) -> ProbaReport
where
    F: Fn(&TestCase) -> Option<radix::module::mir::MirFunctionId>,
    C: Fn(radix::module::mir::MirFunctionId) -> std::convert::Infallible,
{
    if options.jobs <= 1 || cases.len() <= 1 {
        let mut executor = JitCaseExecutor::new(&function_for, &child);
        let mut report = ProbaReport::default();
        for case in cases {
            let started = Instant::now();
            let one = run_proba_cases(
                unit_path,
                std::slice::from_ref(case),
                &case_run_options(options, include_ignored),
                &mut executor,
            );
            let elapsed = started.elapsed().as_millis();
            let stop = record_case_results(&mut report, metadata, one, unit_path, elapsed);
            if options.fail_fast && stop {
                break;
            }
        }
        return report;
    }

    let case_opts = case_run_options(options, include_ignored);
    let has_focused = has_solum_cases(cases);
    let mut slots: Vec<Option<(CaseResult, u128)>> = vec![None; cases.len()];
    let mut pending_parallel: Vec<(usize, bool, Option<ForkAttemptSpec>)> = Vec::new();
    let mut executor = JitCaseExecutor::new(&function_for, &child);

    let flush_parallel = |pending: &mut Vec<(usize, bool, Option<ForkAttemptSpec>)>,
                          slots: &mut [Option<(CaseResult, u128)>]|
     -> bool {
        if pending.is_empty() {
            return false;
        }
        let entries = std::mem::take(pending);
        let specs: Vec<Option<ForkAttemptSpec>> =
            entries.iter().map(|(_, _, spec)| *spec).collect();
        let mut stopped = false;
        run_attempts_parallel(&child, &specs, options.jobs, |p_idx, result, elapsed_ms| {
            let (orig_idx, expect_failure, spec) = entries[p_idx];
            let case = &cases[orig_idx];
            let attempt = match result {
                Ok(attempt) => attempt,
                Err(reason) => {
                    let message = if spec.is_none() {
                        format!(
                            "proba case {:?} has no lowered MIR function (def #{})",
                            case.name, case.def_id.0
                        )
                    } else {
                        reason
                    };
                    Attempt::without_output(AttemptVerdict::Refused(message))
                }
            };
            let row = finish_attempt(unit_path, case, attempt, expect_failure);
            let stop = options.fail_fast && result_is_failure(&row);
            if stop {
                stopped = true;
            }
            slots[orig_idx] = Some((row, elapsed_ms));
            stop
        });
        stopped
    };

    for (idx, case) in cases.iter().enumerate() {
        let Some(planned) = plan_case(unit_path, case, &case_opts, has_focused) else {
            continue;
        };
        match planned {
            PlannedCase::Skipped(row) => {
                slots[idx] = Some((row, 0));
            }
            PlannedCase::Failed(row) => {
                if options.fail_fast {
                    // Preserve serial prefix semantics: flush already-queued earlier cases before
                    // recording this planned failure and stopping.
                    if flush_parallel(&mut pending_parallel, &mut slots) {
                        break;
                    }
                    slots[idx] = Some((row, 0));
                    break;
                }
                slots[idx] = Some((row, 0));
            }
            PlannedCase::Run {
                timeout,
                repeats,
                expect_failure,
            } => {
                if repeats <= 1 {
                    let spec =
                        function_for(case).map(|function| ForkAttemptSpec { function, timeout });
                    pending_parallel.push((idx, expect_failure, spec));
                } else {
                    // Flush preceding parallel cases so repeated cases execute in inventory order.
                    if flush_parallel(&mut pending_parallel, &mut slots) {
                        break;
                    }
                    let started = Instant::now();
                    let one = run_proba_cases(
                        unit_path,
                        std::slice::from_ref(case),
                        &case_opts,
                        &mut executor,
                    );
                    let elapsed = started.elapsed().as_millis();
                    if let Some(mut row) = one.results.into_iter().next() {
                        row.unit_path = unit_path.to_path_buf();
                        let stop = options.fail_fast && result_is_failure(&row);
                        slots[idx] = Some((row, elapsed));
                        if stop {
                            break;
                        }
                    }
                }
            }
        }
    }

    flush_parallel(&mut pending_parallel, &mut slots);

    let mut report = ProbaReport::default();
    for slot in slots.into_iter().flatten() {
        let (mut row, elapsed_ms) = slot;
        row.unit_path = unit_path.to_path_buf();
        metadata.durations_ms.insert(result_key(&row), elapsed_ms);
        report.results.push(row);
    }
    report
}

/// Proba's selection inputs for one already-selected case: this module owns selection, so proba
/// sees an unconstrained selection and decides only modifiers, skips, and verdicts.
fn case_run_options(options: &TestRunOptions, include_ignored: bool) -> CaseRunOptions<'static> {
    static NO_SELECTION: TestSelection = TestSelection {
        name: None,
        suite: None,
        tag: None,
    };
    CaseRunOptions {
        selection: &NO_SELECTION,
        harness_filter: None,
        exact: false,
        include_ignored,
        default_timeout_secs: options.default_timeout_secs,
    }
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
fn is_solum_case(case: &TestCase) -> bool {
    case.modifiers
        .iter()
        .any(|modifier| matches!(modifier, proba::ProbaModifierView::Only))
}

/// Retain only source-focused cases in inventory order; a requested focus with no marks is empty.
fn focused_cases(cases: &[TestCase]) -> Vec<TestCase> {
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
/// Select single-file closure scoping for a named source file unless `--package` forced package-wide mode.
fn effective_test_scope(
    input: &Path,
    package_wide: bool,
) -> radix::program::analyze::TestDiscoveryScope {
    if !package_wide && input.is_file() && input.file_name().is_none_or(|name| name != "faber.toml")
    {
        radix::program::analyze::TestDiscoveryScope::SingleFile
    } else {
        radix::program::analyze::TestDiscoveryScope::PackageWide
    }
}

/// Enumerate `--list` cases directly from parsed AST units without semantic or MIR passes.
fn list_package_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    proba_filter: Option<&TestSourceFilter>,
    focused: bool,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
    let scope = effective_test_scope(input, options.package_wide);
    let inventory =
        match package::discover_package_tests_parse_only(config, input, proba_filter, scope) {
            Ok(inventory) => inventory,
            Err(diagnostics) => {
                return Err(package_analysis_failure(
                    &diagnostics,
                    options.diagnostic_mode,
                    options.diagnostics_locale_pack.as_ref(),
                ));
            }
        };
    Ok(collect_listed_inventory_report(
        &inventory,
        options,
        proba_filter,
        focused,
    ))
}

fn collect_listed_inventory_report(
    inventory: &radix::program::test_list::ParsedTestInventory,
    options: &TestRunOptions,
    proba_filter: Option<&TestSourceFilter>,
    focused: bool,
) -> (ProbaReport, bool, RunMetadata) {
    let unmatched_include = proba_filter.is_some_and(|filter| {
        unmatched_include_filter(&filter.include, inventory.loaded_unit_paths.iter())
    });
    if unmatched_include {
        return (ProbaReport::default(), true, RunMetadata::default());
    }
    let mut test_units = Vec::new();
    for unit in &inventory.units {
        let cases = inventory_parsed_cases(&unit.program, &unit.interner);
        if !cases.is_empty() {
            test_units.push((unit.path.clone(), cases));
        }
    }
    let focused = focused
        || (!proba::forbid_solum() && test_units.iter().any(|(_, cases)| has_solum_cases(cases)));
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
    (report, false, RunMetadata::default())
}

pub(super) fn run_package_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    proba_filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
    if options.list {
        return list_package_with_options(config, input, options, proba_filter, focused);
    }
    let scope = effective_test_scope(input, options.package_wide);
    let package =
        match package::analyze_package_for_tests_with_scope(config, input, proba_filter, scope) {
            Ok(package) => package,
            Err(diagnostics) => {
                return Err(package_analysis_failure(
                    &diagnostics,
                    options.diagnostic_mode,
                    options.diagnostics_locale_pack.as_ref(),
                ));
            }
        };
    run_analyzed_package_with_options(
        config,
        input,
        package,
        scope,
        options,
        proba_filter,
        include_ignored,
        focused,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_analyzed_package_with_options(
    config: &Config,
    input: &Path,
    package: radix::program::analyze::AnalyzedProgram,
    scope: radix::program::analyze::TestDiscoveryScope,
    options: &TestRunOptions,
    proba_filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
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

    let single_file_entry = (scope == radix::program::analyze::TestDiscoveryScope::SingleFile)
        .then(|| radix::program::paths::normalize_path(&package.spec.entry));
    let single_file_test_section = single_file_entry
        .as_deref()
        .map(radix::program::test_sections::test_section_unit_path);
    let mut test_units = Vec::new();
    for unit in package.nodes.values() {
        if let Some(entry) = single_file_entry.as_ref()
            && unit.path != *entry
            && single_file_test_section.as_ref() != Some(&unit.path)
        {
            continue;
        }
        let cases = inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
        if !cases.is_empty() {
            test_units.push((unit.path.clone(), cases));
        }
    }
    // Package-wide focus is decided before per-unit selection or lowering. A source filter can
    // remove a file before inventory, but a case query cannot narrow the scope of focus.
    let focused = focused
        || (!proba::forbid_solum() && test_units.iter().any(|(_, cases)| has_solum_cases(cases)));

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
                crate::postprocess::print_diagnostics(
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
/// CPU sessions retain device-form kernels; each attempt's child opens its own session when the
/// case reaches kernels, so session setup is included in the case's wall time and its deadline.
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
            radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                radix::module::diagnostics::DiagnosticId::TestUnitMissingFromPackage,
                format!(
                    "test unit is not part of the analyzed package: {}",
                    unit_path.display()
                ),
            )
            .with_file(unit_path.display().to_string()),
        ]));
    };
    let root_id = root_id.clone();
    let package = analyzed.scoped_to_closure(&root_id);

    let Some(unit) = package.nodes.get(&root_id) else {
        return Err(UnitFailure::Setup(vec![
            radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                radix::module::diagnostics::DiagnosticId::TestUnitMissingFromPackage,
                format!(
                    "test unit was not retained in its local package closure: {}",
                    unit_path.display()
                ),
            )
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

    // Run the selected cases serially. `session` says how a case reaches device work: the CPU
    // session over the linked package, or none (host tensors only, kernels refused by name).
    let mut run_cases = |validated: &radix::module::mir::ValidatedMir<'_>,
                         function_ids: &radix::program::mir::TestFunctionIds,
                         session: CaseDeviceSession<'_, '_>| {
        let Some(interner) = validated.validation().interner.as_interner() else {
            return blocked_unit_report_with_options(
                unit_path,
                &cases,
                options,
                false,
                "test lowering produced no interner context",
            );
        };
        // The linker's map names each case's merged function; a case it did not map is blocked.
        run_unit_cases_with_shared_jit(
            unit_path,
            &cases,
            options,
            include_ignored,
            validated,
            interner,
            &session,
            |case| {
                function_ids
                    .get(&(unit_path.to_path_buf(), case.def_id))
                    .copied()
            },
            metadata,
        )
    };

    if options.cpu_session {
        return crate::device_cli::cpu_proba::with_linked_test_package_lowered_mir(
            package,
            &scope,
            config,
            |lowered, function_ids| {
                run_cases(
                    &lowered.validated,
                    function_ids,
                    CaseDeviceSession::Cpu {
                        input,
                        lowered,
                        workers: options.cpu_workers,
                        deterministic_kernels: config.deterministic_kernels,
                        providers_none: config.providers_none,
                        partitions: options.cpu_partitions.unwrap_or(std::num::NonZeroU32::MIN),
                    },
                )
            },
        )
        .map_err(UnitFailure::Link);
    }

    package::mir::with_linked_test_package_mir(
        package,
        &scope,
        config,
        |validated, function_ids| run_cases(validated, function_ids, CaseDeviceSession::Absent),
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
    cases: &[TestCase],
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
        });
    }
    report
}

/// Apply exact name/suite/tag constraints, then positive query OR and negative query exclusion.
///
/// Nonempty groups must all match; empty groups impose no restriction. Focus, source skips,
/// timeouts, and file-loading patterns are deliberately outside this predicate.
fn case_matches_options(unit_path: &Path, case: &TestCase, options: &TestRunOptions) -> bool {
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
fn case_query_matches(query: &str, unit_path: &Path, case: &TestCase, exact: bool) -> bool {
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
fn case_display_path(case: &TestCase) -> String {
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
fn list_report(unit_path: &Path, cases: &[TestCase]) -> ProbaReport {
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
    json: bool,
    metadata: &RunMetadata,
    list: bool,
) {
    if json {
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
    if let Some(rest) = reason.strip_prefix("clif target declines: ") {
        // The JIT's refusal repeats its shape after `; gaps:`; group by the first shape.
        return rest
            .split("; gaps:")
            .next()
            .unwrap_or(rest)
            .trim()
            .to_owned();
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
pub(super) struct PackageAnalysisFailure {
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

/// Print single-source frontend diagnostics with locale policy; MIR errors use their stored
/// messages. Exit classification is deliberately left to the caller.
fn print_run_error(
    error: &SourceRunError,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    match error {
        SourceRunError::Frontend(diagnostics) => {
            crate::postprocess::print_diagnostics(
                diagnostics,
                diagnostic_mode,
                diagnostics_locale_pack,
            );
        }
        SourceRunError::Mir(messages) => {
            for message in messages {
                eprintln!("error: {message}");
            }
        }
    }
}

#[cfg(test)]
#[path = "test_device_selection_test.rs"]
mod test_device_selection_tests;

#[cfg(test)]
#[path = "test_cmd_scope_list_test.rs"]
mod test_cmd_scope_list_tests;
