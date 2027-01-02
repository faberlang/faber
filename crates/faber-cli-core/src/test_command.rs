//! Shared command routing, validation, and package orchestration for `faber test`.
//!
//! Both the host-only command module (`commands::test`) and the device-runtime adapter
//! (`device_cli::test_cmd`) route CLI argument validation, device/worker/partition checks,
//! standalone/package dispatch, empty-run exit policy, and package-analysis error rendering here.
//! Feature-dependent dispatch, external device-plugin forwarding, CLI phase accounting, IR cache
//! hook installation, and concrete JIT/device sessions remain at the adapter edges via
//! [`TestBackend`].

use crate::cli_surface::{Providers, TestArgs};
use crate::exit_status;
use crate::input_shape::locale_without_package_error;
use crate::library;
use crate::package;
use crate::postprocess;
use crate::test_discovery::{
    effective_test_scope, list_package_with_options, unmatched_include_filter,
};
use crate::test_discovery::{list_report, merge_in_memory_test_section};
use crate::test_execution::{UnitFailure, blocked_unit_report_with_options};
use crate::test_report::{RunMetadata, print_report, result_is_failure};
use crate::test_selection::TestRunOptions;
use crate::test_selection::{case_matches_options, focused_cases};
use proba::inventory_parsed_cases;
use proba::{ProbaReport, has_solum_cases, inventory_cases};
use radix::module::diagnostics::Diagnostic;
use radix::module::driver::Config;
use radix::module::driver::Session;
use radix::module::lexer::Interner;
use radix::module::locale::LocalePack;
use radix::module::mir::LoweredMirUnit;
use radix::program::analyze::{AnalyzedProgram, TestDiscoveryScope};
use radix::program::mir::DeviceSelection;
use radix::program::test_source_filter::TestSourceFilter;
use radix::services::DiagnosticMode;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

/// Edge policy hooks supplied by the host-only (`commands::test`) or device-runtime
/// (`device_cli::test_cmd`) entry point.
pub trait TestBackend {
    /// Backend-specific device/session configuration resolved once per command invocation.
    type DeviceSession: Copy;

    /// Called after [`device_selection_refusal`] passes and before worker/partition validation.
    ///
    /// The host-only route uses this hook to forward explicit CPU invocations to an external
    /// device plugin; the in-tree device-runtime route leaves it as a no-op.
    fn maybe_forward_device_plugin(&self, _args: &TestArgs, _input_path: &Path) {}

    /// Build the backend session handle from resolved CLI/manifest worker and partition counts.
    fn resolve_device_session(
        &self,
        selection: DeviceSelection,
        cpu_workers: Option<NonZeroU32>,
        cpu_partitions: Option<NonZeroU32>,
        jobs: usize,
        available_cpus: usize,
    ) -> Self::DeviceSession;

    /// Execute one isolated, scoped package test unit with the backend's linker and JIT session.
    #[allow(clippy::too_many_arguments)]
    fn run_package_test_unit(
        &self,
        config: &Config,
        input: &Path,
        analyzed: &AnalyzedProgram,
        unit_path: &Path,
        options: &TestRunOptions,
        device: Self::DeviceSession,
        include_ignored: bool,
        focused: bool,
        metadata: &mut RunMetadata,
    ) -> Result<ProbaReport, UnitFailure>;

    /// Execute selected cases from a lowered single-source in-memory unit (used by tests).
    #[allow(clippy::too_many_arguments)]
    fn run_lowered_source_cases(
        &self,
        session: &Session,
        name: &str,
        lowered: &LoweredMirUnit<'_>,
        interner: &Interner,
        cases: &[proba::TestCase],
        options: &TestRunOptions,
        device: Self::DeviceSession,
        include_ignored: bool,
        metadata: &mut RunMetadata,
    ) -> ProbaReport;
}

/// Validated invocation state ready to dispatch to single-file or package execution.
pub struct ResolvedTestInvocation<D> {
    pub input_path: PathBuf,
    pub input_route: package::TestInputRoute,
    pub config: Config,
    pub options: TestRunOptions,
    pub device: D,
    pub proba_filter: Option<TestSourceFilter>,
}

/// Early CLI/configuration refusal with its matched process exit status.
#[derive(Debug)]
pub enum TestInvocationError {
    /// Print `message` to stderr and exit with `status`.
    Message { status: i32, message: String },
    /// Render `diagnostic` with `diagnostic_mode` and exit with its diagnostic class status.
    Diagnostic {
        status: i32,
        diagnostic: Box<Diagnostic>,
        diagnostic_mode: DiagnosticMode,
    },
}

impl TestInvocationError {
    fn usage(message: impl Into<String>) -> Self {
        Self::Message {
            status: exit_status::USAGE,
            message: message.into(),
        }
    }

    fn from_diag_message(diag: &Diagnostic) -> Self {
        Self::Message {
            status: exit_status::status_for_diagnostic(diag),
            message: format!("error: {}", diag.message),
        }
    }

    #[allow(dead_code)]
    pub fn status(&self) -> i32 {
        match self {
            Self::Message { status, .. } | Self::Diagnostic { status, .. } => *status,
        }
    }

    fn print_and_exit(self) -> ! {
        match self {
            Self::Message { status, message } => {
                eprintln!("{message}");
                exit_status::exit_with(status);
            }
            Self::Diagnostic {
                status,
                diagnostic,
                diagnostic_mode,
            } => {
                postprocess::print_diagnostics(
                    std::slice::from_ref(&*diagnostic),
                    diagnostic_mode,
                    None,
                );
                exit_status::exit_with(status);
            }
        }
    }
}

/// Shared `faber test` command driver for both host-only and device-runtime entry points.
pub fn run_test_command<B: TestBackend>(args: &TestArgs, backend: &B) -> ! {
    if let Err(err) = validate_diagnostic_args(&args.diagnostics) {
        err.print_and_exit();
    }
    if let Some(name) = args.only_in.as_deref() {
        proba::set_solum_in_environment(name);
    }
    if args.forbid_only {
        proba::set_forbid_solum(true);
    }
    let resolved = match resolve_test_invocation(args, backend) {
        Ok(resolved) => resolved,
        Err(err) => err.print_and_exit(),
    };
    let (report, unmatched_include, metadata) = match resolved.input_route {
        package::TestInputRoute::SingleFile => {
            library::configure_embedded_library_home_if_unset();
            let (report, metadata) = run_single_file_with_options(
                &resolved.config,
                &resolved.input_path,
                &resolved.options,
                resolved.device,
                args.include_ignored,
                args.focused,
                backend,
            );
            (report, false, metadata)
        }
        package::TestInputRoute::Package => match run_package_with_options(
            &resolved.config,
            &resolved.input_path,
            &resolved.options,
            resolved.device,
            resolved.proba_filter.as_ref(),
            args.include_ignored,
            args.focused,
            backend,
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

    let code = finalize_test_report(
        &report,
        unmatched_include,
        &resolved.options,
        &resolved.config,
        args,
        &metadata,
    );
    exit_status::exit_with(code);
}

/// Validate `--allow`, `--warn`, and `--deny` diagnostic selectors against the compiler catalog.
pub fn validate_diagnostic_args(
    diagnostics: &crate::cli_surface::DiagnosticsArgs,
) -> Result<(), TestInvocationError> {
    for (flag, selectors) in [
        ("--allow", &diagnostics.allow),
        ("--warn", &diagnostics.warn),
        ("--deny", &diagnostics.deny),
    ] {
        for selector in selectors {
            if !radix::module::is_known_diagnostic_selector(selector) {
                return Err(TestInvocationError::usage(format!(
                    "error: unknown diagnostic code or group '{selector}' passed to {flag}"
                )));
            }
        }
    }
    Ok(())
}

/// Validate CLI flags, resolve device/worker/locale/target policy, and build [`TestRunOptions`].
///
/// The only side effect is `backend.maybe_forward_device_plugin` (used only by the host-only
/// edge to exec an external `faber-device-cpu` plugin when requested).
pub fn resolve_test_invocation<B: TestBackend>(
    args: &TestArgs,
    backend: &B,
) -> Result<ResolvedTestInvocation<B::DeviceSession>, TestInvocationError> {
    // Package discovery requires absolute inputs; absolutizing here (same seam
    // as the package build/check/run routes) keeps `.`, relative, and absolute
    // paths resolving to one package root.
    let input_path = package::absolutize_path(&args.path);
    if let Some(message) = locale_without_package_error(
        args.source.locale.as_deref(),
        &[args.path.display().to_string()],
        false,
    ) {
        return Err(TestInvocationError::usage(format!("error: {message}")));
    }
    let diagnostic_mode = if args.diagnostics.no_diagnostics {
        DiagnosticMode::Normal
    } else {
        DiagnosticMode::Diagnostics
    };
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
        return Err(TestInvocationError::Diagnostic {
            status: exit_status::status_for_diagnostic(&diagnostic),
            diagnostic,
            diagnostic_mode,
        });
    }

    // `--device` > manifest `[device] device` > `cpu`, the same precedence as
    // `faber run`. Under `--no-package`, skip manifest discovery and resolve only
    // from CLI flags so a nearby manifest cannot override single-file testing.
    let selection = if args.routing.no_package {
        args.device
            .map_or(DeviceSelection::Cpu, package::DeviceChoice::selection)
    } else {
        package::resolve_device_selection(args.device, &input_path)
            .map_err(|diag| TestInvocationError::from_diag_message(&diag))?
    };
    if let Some(message) = device_selection_refusal(selection) {
        return Err(TestInvocationError::usage(message));
    }
    backend.maybe_forward_device_plugin(args, &input_path);

    // Resolve worker counts before constructing a session so an inapplicable `--threads` is
    // rejected rather than silently ignored on a non-CPU route.
    let cpu_workers = if args.routing.no_package {
        if let Some(threads) = args.threads {
            if selection != DeviceSelection::Cpu {
                return Err(TestInvocationError::usage(
                    "error: `--threads` requires `--device cpu`",
                ));
            }
            NonZeroU32::new(threads)
        } else {
            None
        }
    } else {
        package::resolve_cpu_threads(args.threads, selection, &input_path)
            .map_err(|diag| TestInvocationError::from_diag_message(&diag))?
    };
    if let Some(message) = partition_selection_refusal(args.partitions, selection) {
        return Err(TestInvocationError::usage(message));
    }
    let cpu_partitions = args.partitions.and_then(NonZeroU32::new);
    if args.routing.no_package
        && (input_path.is_dir()
            || input_path
                .file_name()
                .is_some_and(|name| name == "faber.toml")
            || !package::has_test_source_extension(&input_path))
    {
        return Err(TestInvocationError::usage(
            "error: `test --no-package` requires a single `.fab` or `.proba` source file, not a directory or manifest",
        ));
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
    let device = backend.resolve_device_session(
        selection,
        cpu_workers,
        cpu_partitions,
        jobs,
        available_cpus,
    );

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
        diagnostic_mode,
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
        package::resolve_diagnostic_policy(&cli_policy, &input_path)
            .map_err(|diag| TestInvocationError::from_diag_message(&diag))?
    };

    // Execution does not emit the manifest's target, but analysis still needs its target policy.
    // Preserve the manifest selection (including its implicit FHIR default); only an input with no
    // manifest receives the executed-route MIR default. A placeholder HIR target would wrongly
    // reject a package whose lane requires a MIR-backed target before it reaches the interpreter.
    let analysis_target = if args.routing.no_package {
        radix::module::codegen::Target::MirClif
    } else {
        package::executed_lane_analysis_target(&package::product_locale_base(), &input_path)
            .map_err(|diag| TestInvocationError::from_diag_message(&diag))?
    };
    let (config, diagnostics_locale_pack) = if args.routing.no_package {
        let (config, diag_pack) = package::no_package_config_with_locale(
            analysis_target,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
        )
        .map_err(|diag| TestInvocationError::from_diag_message(&diag))?;
        let kernel = package::KernelPolicy {
            device_mode: args.kernel.device_mode.to_compiler(),
            safe: args.kernel.safe,
            deterministic: args.kernel.deterministic,
            providers: args.kernel.providers.map(Providers::choice),
        };
        (
            kernel.apply(config.with_diagnostic_policy(diagnostic_policy), None),
            diag_pack,
        )
    } else {
        let (config, locale_pack) = package::config_with_locale(
            analysis_target,
            &input_path,
            args.source.locale.as_deref(),
            args.diagnostics.diagnostics_locale.as_deref(),
        )
        .map_err(|diag| TestInvocationError::from_diag_message(&diag))?;
        (
            args.kernel.apply_to_config(
                config.with_diagnostic_policy(diagnostic_policy),
                &input_path,
            ),
            locale_pack,
        )
    };
    options.diagnostics_locale_pack = diagnostics_locale_pack;

    Ok(ResolvedTestInvocation {
        input_path,
        input_route,
        config,
        options,
        device,
        proba_filter,
    })
}

/// Apply empty-run policy, emit the report, and return the final process exit status.
pub fn finalize_test_report(
    report: &ProbaReport,
    unmatched_include: bool,
    options: &TestRunOptions,
    config: &Config,
    args: &TestArgs,
    metadata: &RunMetadata,
) -> i32 {
    if report.results.is_empty() {
        let detail = empty_run_detail(
            unmatched_include,
            options.diagnostics_locale_pack.as_ref(),
            config.locale_pack.as_ref(),
        );
        let code = empty_run_exit_code(args.allow_no_tests);
        if code == 0 {
            eprintln!("warning: {detail}");
            print_report(report, args.nocapture, args.json, metadata, args.list);
        } else {
            eprintln!("error: {detail}");
        }
        return code;
    }

    print_report(report, args.nocapture, args.json, metadata, args.list);
    i32::from(!report.success())
}

/// Return true when `args` or the input package manifest explicitly requested `--device cpu`.
#[cfg_attr(feature = "device-runtime", allow(dead_code))]
pub fn is_explicit_cpu_request(args: &TestArgs, input_path: &Path) -> bool {
    matches!(args.device, Some(package::DeviceChoice::Cpu))
        || (!args.routing.no_package
            && matches!(
                package::resolve_manifest_device_selection(input_path),
                Ok(Some(DeviceSelection::Cpu))
            ))
}

/// Refuse `--partitions` when `faber test` is not running on `--device cpu`.
pub fn partition_selection_refusal(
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
/// `cpu` (a CPU device session per case). This checks route policy, not whether the host has a
/// compatible device.
pub fn device_selection_refusal(selection: DeviceSelection) -> Option<String> {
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
pub fn empty_run_detail(
    unmatched_include: bool,
    message_pack: Option<&LocalePack>,
    source_pack: Option<&LocalePack>,
) -> String {
    if unmatched_include {
        "--include matched no *.proba sources".to_owned()
    } else {
        let keyword = |pack: Option<&LocalePack>, key: &str, fallback: &str| {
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
        let diagnostic = Diagnostic::from_id(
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
pub fn empty_run_exit_code(allow_no_tests: bool) -> i32 {
    i32::from(!allow_no_tests)
}

/// Bounded default test concurrency from host logical CPU count: `min(4, max(1, cpus / 2))`.
/// Keeps copy-on-write forked workers productive without oversubscribing cores or memory;
/// callers can override in either direction via `-j` / `--jobs`.
pub fn default_test_jobs_for_cpus(available_cpus: usize) -> usize {
    (available_cpus / 2).clamp(1, 4)
}

/// Why a single-source run stopped before any case executed.
#[allow(dead_code)]
#[derive(Debug)]
pub enum SourceRunError {
    /// Source preparation or semantic analysis failed.
    Frontend(Vec<Diagnostic>),
    /// Whole-unit MIR lowering or validation failed.
    Mir(Vec<String>),
}

/// Read one UTF-8 source and delegate inventory/execution via the manifest-less single-file route.
fn run_single_file_with_options<B: TestBackend>(
    config: &Config,
    path: &Path,
    options: &TestRunOptions,
    device: B::DeviceSession,
    include_ignored: bool,
    focused: bool,
    backend: &B,
) -> (ProbaReport, RunMetadata) {
    if let Err(err) = std::fs::read_to_string(path) {
        eprintln!("error: could not read {}: {err}", path.display());
        exit_status::exit_no_input();
    }
    match run_no_package_file_with_options(
        config,
        path,
        options,
        device,
        include_ignored,
        focused,
        backend,
    ) {
        Ok(result) => result,
        Err(failure) => {
            eprintln!("{failure}");
            exit_status::exit_with(failure.status);
        }
    }
}

/// List or execute one standalone `--no-package` file (including any `+++ faber test` section)
/// via a manifest-less single-file spec without discovering or reading any `faber.toml`.
pub fn run_no_package_file_with_options<B: TestBackend>(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    device: B::DeviceSession,
    include_ignored: bool,
    focused: bool,
    backend: &B,
) -> Result<(ProbaReport, RunMetadata), PackageAnalysisFailure> {
    crate::test_discovery::run_no_package_file_with_options(
        config,
        input,
        options,
        focused,
        |diagnostics| {
            package_analysis_failure(
                diagnostics,
                options.diagnostic_mode,
                options.diagnostics_locale_pack.as_ref(),
            )
        },
        |package, scope| {
            run_analyzed_package_with_options(
                config,
                input,
                package,
                scope,
                options,
                device,
                None,
                include_ignored,
                focused,
                backend,
            )
        },
    )
}

#[allow(dead_code)]
fn single_source_list_locale_loader(
    path: &Path,
    locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    if path.is_file() {
        package::load_locale_pack_for_input(path, locale)
    } else if let Some(locale) = locale {
        package::embedded_conversion_locale_pack(locale.trim()).map(Some)
    } else {
        Ok(None)
    }
}

/// Analyze prepared in-memory source with coherent HIR/arenas, select cases, then list or run.
#[allow(clippy::too_many_arguments, dead_code)]
pub fn run_source_with_options<B: TestBackend>(
    session: &Session,
    name: &str,
    source: &str,
    options: &TestRunOptions,
    device: B::DeviceSession,
    include_ignored: bool,
    focused: bool,
    backend: &B,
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
            if diagnostics.iter().any(Diagnostic::is_error) {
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
            reduction_labeled_coordinates: std::sync::Arc::new(
                analysis.presentation.loops.labeled_coordinates.clone(),
            ),
            reduction_group_key_candidates: std::sync::Arc::new(
                analysis.presentation.loops.group_key_candidates.clone(),
            ),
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
    let mut metadata = RunMetadata::default();
    let report = backend.run_lowered_source_cases(
        session,
        name,
        &lowered,
        interner,
        &cases,
        options,
        device,
        include_ignored,
        &mut metadata,
    );
    Ok((report, metadata))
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
#[allow(clippy::too_many_arguments)]
pub fn run_package_with_options<B: TestBackend>(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    device: B::DeviceSession,
    proba_filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
    backend: &B,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
    if options.list {
        return list_package_with_options(config, input, options, proba_filter, focused).map_err(
            |diagnostics| {
                package_analysis_failure(
                    &diagnostics,
                    options.diagnostic_mode,
                    options.diagnostics_locale_pack.as_ref(),
                )
            },
        );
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
        device,
        proba_filter,
        include_ignored,
        focused,
        backend,
    )
}

/// Run all selected units of an already-analyzed package through `backend`.
#[allow(clippy::too_many_arguments)]
pub fn run_analyzed_package_with_options<B: TestBackend>(
    config: &Config,
    input: &Path,
    package: AnalyzedProgram,
    scope: TestDiscoveryScope,
    options: &TestRunOptions,
    device: B::DeviceSession,
    proba_filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
    backend: &B,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
    if package.diagnostics.iter().any(Diagnostic::is_error) {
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

    let single_file_entry = (scope == TestDiscoveryScope::SingleFile)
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
        match backend.run_package_test_unit(
            config,
            input,
            &package,
            &unit_path,
            options,
            device,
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
                postprocess::print_diagnostics(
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

/// Unit-link failure reason: name the blocking MIR gap from diagnostics when present, otherwise
/// the generic link/lower fallback.
fn unit_link_block_reason(diagnostics: &[Diagnostic]) -> String {
    blocking_gap_from_diagnostics(diagnostics)
        .unwrap_or_else(|| "unit failed to link/lower for runner proba execution".to_owned())
}

/// First error message containing a recognized MIR-gap phrase, or `None` for generic failures.
fn blocking_gap_from_diagnostics(diagnostics: &[Diagnostic]) -> Option<String> {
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

/// Rendered package-analysis failure returned to the command rather than exiting in helpers.
///
/// The exit status follows diagnostic classification, not a hard-coded source-error status.
#[derive(Debug)]
pub struct PackageAnalysisFailure {
    /// Diagnostics (if any) followed by the package-analysis summary, ready for stderr.
    pub rendered: String,
    /// Shared compile-failure status derived from the original diagnostic list.
    pub status: i32,
}

impl std::fmt::Display for PackageAnalysisFailure {
    /// Write the stored diagnostic text without printing or choosing process policy.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.rendered)
    }
}

/// Pair rendered diagnostics and a summary with their shared compile-failure exit status.
fn package_analysis_failure(
    diagnostics: &[Diagnostic],
    diagnostic_mode: DiagnosticMode,
    diagnostics_locale_pack: Option<&LocalePack>,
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
pub fn render_package_analysis_diagnostics(
    diagnostics: &[Diagnostic],
    diagnostic_mode: DiagnosticMode,
    diagnostics_locale_pack: Option<&LocalePack>,
) -> String {
    if diagnostic_mode == DiagnosticMode::Diagnostics {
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
