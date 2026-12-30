//! Package-test source selection and a timed wait for package analysis.
//!
//! The test command supplies a source path plus include/exclude filters. An explicit `.proba`
//! path replaces includes but preserves excludes, selecting loaded test-source roots rather
//! than merely filtering already-loaded cases. This still uses pattern matching, not exact file
//! identity: a root-level basename can also admit a same-named nested suite. Production imports
//! remain available to the compiler. `radix::program::analyze` owns graph discovery and semantic
//! analysis; this adapter supplies product seams and returns its analyzed package.
//!
//! Before starting the timed worker, a best-effort discovery snapshot records selected and
//! discovered test names for diagnostics. That snapshot is outside the budget. The worker uses
//! a larger stack; timeout returns a diagnostic without cancelling the detached worker. Spawn
//! failure uses the same refusal path, while a joined worker panic resumes on the caller.
//! These helpers read source/manifest files and create a thread; analysis may evaluate compile-time
//! initializers when enabled. They do not execute test bodies or print diagnostics;
//! `commands::test` owns case selection and execution. The compiler's cooperative analysis deadline
//! remains active independently of this receiver timeout. Only the receiver wait is timed:
//! input normalization, filter preparation, discovery, configuration cloning, and thread setup
//! happen first. Joining a worker that has sent its result may also extend the overall call.

use radix::module::diagnostics::Diagnostic;
use radix::module::driver::Config;
use radix::program::analyze::{AnalyzedProgram, TestDiscoveryScope};
use radix::program::source_files::is_proba_source_path;
use radix::program::test_list::ParsedTestInventory;
use radix::program::test_source_filter::TestSourceFilter;
use std::path::{Component, Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// Default 30-second wait for the analysis worker, excluding the descent snapshot.
///
/// Gradus package
/// `test --list` elapsed-wall measurements on an M1 Mac were debug 21.11, 15.25, and 12.15 s;
/// release 2.75, 2.47, and 1.98 s (three runs each). These include startup and listing overhead,
/// not test bodies.
/// Keep 30 s: even the slowest observed debug run completed with 8.89 s of headroom, and the
/// analysis worker is only part of that wall time; release completed within 2.75 s. The
/// measurements do not justify profile scaling.
///
/// Unlike between-module budget checks, a receiver timeout can return even when one module
/// never completes. It limits waiting for a result, not the worker's lifetime or the complete
/// analysis adapter's elapsed time.
pub(crate) const PACKAGE_TEST_ANALYZE_BUDGET: Duration = Duration::from_secs(30);

/// Extra stack for recursive analysis, in bytes; independent of the wall-clock budget.
const ANALYZE_THREAD_STACK_SIZE: usize = 8 * 1024 * 1024;
/// Maximum source names rendered per diagnostic list; snapshots themselves remain complete.
const MAX_DESCENT_NAMES: usize = 24;

/// Build the `*.proba` load filter for a `faber test` input.
///
/// A named `.proba` file replaces `--include` with its source-root-relative spelling, preserving
/// `--exclude`. Directory/package-root inputs keep the caller's patterns as given. Selection is
/// delegated to `TestSourceFilter`: `*` is a wildcard and a bare root-level filename also matches
/// that basename below nested directories. An explicit path is not an exact-file identity check.
///
/// Returns `None` only for a non-`.proba` input with both lists empty, meaning no source filter.
/// An explicit file always produces `Some`, even if an exclusion subsequently rejects it.
/// Discovery chooses the source root, falling back to the input's parent on failure; discovery
/// errors are not diagnosed here. The `.proba` classification is based on the path spelling;
/// this helper does not require the named file to exist or enumerate individual test cases.
pub fn test_source_filter_for_input(
    input: &Path,
    include: Vec<String>,
    exclude: Vec<String>,
) -> Option<TestSourceFilter> {
    let input = super::absolutize_path(input);
    let existing = if include.is_empty() && exclude.is_empty() {
        None
    } else {
        Some(TestSourceFilter { include, exclude })
    };
    if !is_proba_source_path(&input) {
        return existing;
    }
    let source_root = source_root_for_input(&input);
    Some(TestSourceFilter::restricting_explicit_proba(
        existing.as_ref(),
        &source_root,
        &input,
    ))
}

/// Analyze test sources into a package graph with explicit-file filtering and a timed wait.
///
/// `config` supplies compiler policy. `proba_filter == None` leaves directory selection
/// unrestricted, but an explicit `.proba` input is restricted even without a filter. Excludes
/// survive that restriction. Reads package/source files and uses a worker thread; does not
/// run test bodies. Success returns the compiler's coherent analyzed package and companion
/// arenas, not a claim that any test passed. The restriction is a source-path pattern, with
/// the basename/wildcard behavior described by `test_source_filter_for_input`; it does not
/// filter individual test names or prevent loading production modules needed by imports.
///
/// Success may include warnings or an empty test inventory. Case-name, suite, tag, and focus
/// selection happen after analysis; this adapter does not lower or link the selected test MIR.
/// Analysis may evaluate compile-time initializers, so returning before a detached worker finishes
/// does not guarantee that all analysis-time activity has stopped.
///
/// # Errors
/// Returns analysis diagnostics on compiler failure. Timeout or worker-spawn failure returns
/// one `package_test_analyze_budget_exceeded` diagnostic with the discovery snapshot. The
/// snapshot itself is not timed, and a timed-out worker is not cancelled. Analysis errors that
/// arrive after timeout are discarded rather than replacing the already returned refusal.
///
/// # Panics
/// Resumes a worker panic if the worker is joined before returning.
/// Optional callback wrapping package-test analysis for opt-in IR cache preflight reuse.
pub type TestPreflightHook = dyn Fn(
    &Config,
    &Path,
    Option<&TestSourceFilter>,
    &dyn Fn() -> Result<AnalyzedProgram, Vec<Diagnostic>>,
) -> Result<AnalyzedProgram, Vec<Diagnostic>>;

thread_local! {
    static TEST_PREFLIGHT_HOOK: std::cell::RefCell<Option<Box<TestPreflightHook>>> =
        const { std::cell::RefCell::new(None) };
}

/// Install a thread-local wrapper around [`analyze_package_for_tests`] (used for IR cache
/// preflight caching in `faber test`).
pub fn set_test_preflight_hook(
    hook: impl Fn(
        &Config,
        &Path,
        Option<&TestSourceFilter>,
        &dyn Fn() -> Result<AnalyzedProgram, Vec<Diagnostic>>,
    ) -> Result<AnalyzedProgram, Vec<Diagnostic>>
    + 'static,
) {
    TEST_PREFLIGHT_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(hook));
    });
}

pub fn analyze_package_for_tests(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    analyze_package_for_tests_with_scope(
        config,
        input,
        proba_filter,
        TestDiscoveryScope::PackageWide,
    )
}

/// Like [`analyze_package_for_tests`], honoring explicit single-file vs package-wide discovery.
///
/// [`TestDiscoveryScope::SingleFile`] bypasses the whole-package IR cache preflight hook and
/// restricts discovery, `+++ faber test` synthesis, and analysis strictly to `input` and its
/// transitive import closure.
///
/// # Errors
/// Returns the same diagnostics as [`analyze_package_for_tests`].
pub fn analyze_package_for_tests_with_scope(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    scope: TestDiscoveryScope,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    if scope == TestDiscoveryScope::PackageWide {
        let hook = TEST_PREFLIGHT_HOOK.with(|cell| cell.borrow_mut().take());
        if let Some(hook) = hook {
            let result = hook(config, input, proba_filter, &|| {
                analyze_package_for_tests_with_budget_and_scope(
                    config,
                    input,
                    proba_filter,
                    scope,
                    PACKAGE_TEST_ANALYZE_BUDGET,
                )
            });
            TEST_PREFLIGHT_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(hook);
            });
            return result;
        }
    }
    analyze_package_for_tests_with_budget_and_scope(
        config,
        input,
        proba_filter,
        scope,
        PACKAGE_TEST_ANALYZE_BUDGET,
    )
}

/// Discover and parse test-bearing units for `faber test --list` without running semantic analysis.
///
/// # Errors
/// Returns discovery, manifest, I/O, frontmatter, locale, or lex/parse diagnostics.
pub fn discover_package_tests_parse_only(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    scope: TestDiscoveryScope,
) -> Result<ParsedTestInventory, Vec<Diagnostic>> {
    let input = super::absolutize_path(input);
    let owned_filter = if scope == TestDiscoveryScope::PackageWide {
        merge_explicit_proba_filter(&input, proba_filter)
    } else {
        None
    };
    let filter = owned_filter.as_ref().or(proba_filter);
    radix::program::test_list::discover_package_tests_parse_only(
        config,
        &input,
        filter,
        scope,
        &super::faber_analysis_seams(),
    )
}

/// Construct manifest-less analysis seams that never probe or validate `faber.toml`.
fn no_package_analysis_seams() -> radix::program::analyze::AnalysisSeams {
    radix::program::analyze::AnalysisSeams {
        locale_loader: no_package_locale_loader,
        manifest_validator: |_| Ok(()),
        resolver_for_package: |config, _| Ok(super::library_resolver_from_config(config)),
    }
}

fn no_package_locale_loader(
    _path: &Path,
    locale: Option<&str>,
) -> Result<Option<radix::module::locale::LocalePack>, Box<Diagnostic>> {
    match locale.map(str::trim).filter(|locale| !locale.is_empty()) {
        Some(locale) => super::embedded_conversion_locale_pack(locale).map(Some),
        None => Ok(None),
    }
}

/// Discover and parse test-bearing units for one standalone `--no-package` file without
/// discovering or reading any manifest.
///
/// # Errors
/// Returns I/O, frontmatter, locale, or lex/parse diagnostics.
pub fn discover_no_package_tests_parse_only(
    config: &Config,
    input: &Path,
) -> Result<ParsedTestInventory, Vec<Diagnostic>> {
    let input = super::absolutize_path(input);
    let spec = radix::program::discovery::standalone_spec_for_file(&input);
    radix::program::test_list::discover_package_tests_parse_only_for_spec(
        config,
        spec,
        None,
        TestDiscoveryScope::SingleFile,
        &no_package_analysis_seams(),
    )
}

/// Analyze one standalone `--no-package` file and its `+++ faber test` section without
/// discovering or reading any manifest.
///
/// # Errors
/// Returns loading, frontmatter, locale, semantic, or deadline diagnostics.
pub fn analyze_no_package_for_tests(
    config: &Config,
    input: &Path,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let input = super::absolutize_path(input);
    let spec = radix::program::discovery::standalone_spec_for_file(&input);
    let resolver = super::library_resolver_from_config(config);
    let config = config.clone();
    let descent_input = input.clone();
    let result = run_with_analyze_budget(PACKAGE_TEST_ANALYZE_BUDGET, move || {
        radix::program::analyze::analyze_package_spec_for_tests_with_scope(
            &config,
            spec,
            &resolver,
            None,
            TestDiscoveryScope::SingleFile,
            &no_package_analysis_seams(),
        )
    });
    match result {
        Ok(value) => value,
        Err(()) => {
            let paths = if is_proba_source_path(&descent_input) {
                vec![descent_input.display().to_string()]
            } else {
                Vec::new()
            };
            let descent = TestRouteDescent {
                input: descent_input.display().to_string(),
                include: Vec::new(),
                selected: paths.clone(),
                discovered: paths,
            };
            Err(vec![bounded_analyze_diagnostic(
                PACKAGE_TEST_ANALYZE_BUDGET,
                &descent,
            )])
        }
    }
}

fn analyze_package_for_tests_with_budget_and_scope(
    config: &Config,
    input: &Path,
    proba_filter: Option<&TestSourceFilter>,
    scope: TestDiscoveryScope,
    budget: Duration,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let input = super::absolutize_path(input);
    let owned_filter = if scope == TestDiscoveryScope::PackageWide {
        merge_explicit_proba_filter(&input, proba_filter)
    } else {
        None
    };
    let filter = owned_filter.as_ref().or(proba_filter);
    // The snapshot explains the requested source set, not live worker progress. Take it before
    // moving owned inputs into the thread; later compiler discovery may observe changed files.
    let descent = test_route_descent_with_scope(&input, filter, scope);
    // Propagate worker-thread analysis phase counts back into the caller's active scope.
    let measure_worker = radix::program::analyze::phase_counts::is_active();
    let result = run_with_analyze_budget(budget, {
        let config = config.clone();
        let input = input.clone();
        let filter = filter.cloned();
        move || {
            let run = || {
                radix::program::analyze::analyze_package_for_tests_with_scope(
                    &config,
                    &input,
                    filter.as_ref(),
                    scope,
                    &super::faber_analysis_seams(),
                )
            };
            if measure_worker {
                let (value, observed) = radix::program::analyze::phase_counts::measure(run);
                (value, Some(observed))
            } else {
                (run(), None)
            }
        }
    });
    match result {
        Ok((value, observed)) => {
            if let Some(observed) = observed {
                radix::program::analyze::phase_counts::merge(observed);
            }
            value
        }
        Err(()) => Err(vec![bounded_analyze_diagnostic(budget, &descent)]),
    }
}

/// Run owned work on an 8 MiB-stack thread with a `budget` timeout on receiving its result.
///
/// A received result is joined before return; joining and thread teardown are outside the
/// receiver timeout, so `budget` is not a strict elapsed-time bound for this function. On
/// timeout the join handle is dropped, not cancelled: the worker may continue effects after
/// this function returns. Each call has its own worker and budget, with no shared concurrency
/// limit. The owned closure must be safe to finish even if its result is never observed. After
/// timeout, a later panic is not resumed on the caller because its join handle has been dropped.
///
/// # Errors
/// `Err(())` conflates timeout, spawn failure, and disconnection after a normal worker exit.
///
/// # Panics
/// Resumes the worker's panic when joining it, including after a disconnected result channel.
pub(crate) fn run_with_analyze_budget<T, F>(budget: Duration, work: F) -> Result<T, ()>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    let spawn = thread::Builder::new()
        .name("faber-test-analyze".to_owned())
        .stack_size(ANALYZE_THREAD_STACK_SIZE)
        .spawn(move || {
            tx.send(work()).ok();
        });
    let Ok(handle) = spawn else {
        return Err(());
    };
    match rx.recv_timeout(budget) {
        Ok(value) => match handle.join() {
            Ok(()) => Ok(value),
            Err(payload) => std::panic::resume_unwind(payload),
        },
        // Dropping a JoinHandle detaches rather than cancels; the owned closure must remain
        // valid after the caller has reported a timeout.
        Err(mpsc::RecvTimeoutError::Timeout) => Err(()),
        Err(mpsc::RecvTimeoutError::Disconnected) => match handle.join() {
            Ok(()) => Err(()),
            Err(payload) => std::panic::resume_unwind(payload),
        },
    }
}

/// Best-effort source-discovery snapshot used only to explain an analysis refusal.
///
/// Empty name lists may mean no test files or a discovery error; this is not an analysis log.
/// The snapshot is neither synchronized with later source changes nor updated by the worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TestRouteDescent {
    /// Display-form input path after product normalization, normally absolute.
    pub input: String,
    /// Include patterns only; empty means no include restriction, not that excludes are empty.
    pub include: Vec<String>,
    /// Discovered `.proba` paths admitted by the filter, relative to the selected source root.
    pub selected: Vec<String>,
    /// All discovered `.proba` paths, including ones excluded from `selected`.
    pub discovered: Vec<String>,
}

/// Snapshot test-source names in discovery order without loading or analyzing test bodies.
///
/// Discovery diagnostics are suppressed to keep this explanatory step from replacing the
/// actual analysis error. A standalone explicit file snapshots only itself rather than enumerating
/// its parent tree. All names are retained here; truncation happens only at rendering.
/// `None` admits every discovered test path. This snapshot omits the exclude patterns themselves
/// and cannot establish which files the later analysis will load through production imports.
#[cfg(test)]
pub(crate) fn test_route_descent(
    input: &Path,
    filter: Option<&TestSourceFilter>,
) -> TestRouteDescent {
    test_route_descent_with_scope(input, filter, TestDiscoveryScope::PackageWide)
}

fn test_route_descent_with_scope(
    input: &Path,
    filter: Option<&TestSourceFilter>,
    scope: TestDiscoveryScope,
) -> TestRouteDescent {
    let input = super::absolutize_path(input);
    let source_root = source_root_for_input(&input);
    // A standalone explicit file or single-file-scoped run does not enumerate the parent tree.
    let standalone = scope == TestDiscoveryScope::SingleFile
        || super::discover_package(&input).is_ok_and(|spec| spec.explicit_file_input);
    let discovered_paths = if standalone {
        vec![input.clone()]
    } else {
        radix::program::source_files::package_source_files(&source_root, true).unwrap_or_default()
    };
    let mut discovered = Vec::new();
    let mut selected = Vec::new();
    for path in discovered_paths {
        if !is_proba_source_path(&path) {
            continue;
        }
        let relative = relative_display(&source_root, &path);
        discovered.push(relative.clone());
        let allowed = match filter {
            None => true,
            Some(filter) => filter.allows_path(&source_root, &path),
        };
        if allowed {
            selected.push(relative);
        }
    }
    TestRouteDescent {
        input: input.display().to_string(),
        include: filter
            .map(|filter| filter.include.clone())
            .unwrap_or_default(),
        selected,
        discovered,
    }
}

/// Build the budget refusal with millisecond duration and capped source lists as arguments.
///
/// An empty include list renders as `(all)`, which does not account for exclusions. Does not
/// print, rerun discovery, or distinguish a worker-spawn failure from an elapsed budget. The
/// lists explain source selection, not which module the worker reached before it stopped
/// responding; the snapshot is taken before that worker starts.
pub(crate) fn bounded_analyze_diagnostic(
    budget: Duration,
    descent: &TestRouteDescent,
) -> Diagnostic {
    let include = if descent.include.is_empty() {
        "(all)".to_owned()
    } else {
        descent.include.join(", ")
    };
    crate::package_diagnostic_error(format!(
        "package test analysis exceeded the {}ms budget while descending from `{}` (include: {include}); selected test sources: {}; discovered test sources: {}",
        budget.as_millis(),
        descent.input,
        join_capped(&descent.selected),
        join_capped(&descent.discovered),
    ))
    .with_file(descent.input.clone())
    .with_arg("issue", "package_test_analyze_budget_exceeded")
    .with_arg("budget_ms", budget.as_millis().to_string())
    .with_arg("phase", "analyze")
    .with_arg("include", include)
    .with_arg("selected", join_capped(&descent.selected))
    .with_arg("discovered", join_capped(&descent.discovered))
}

/// Reassert an explicit file's inclusion pattern even when the caller skipped filtering.
///
/// This uses the same pattern conversion as the public filter builder, not canonical identity.
/// `None` means the input is not a `.proba` file and the existing filter should be reused.
fn merge_explicit_proba_filter(
    input: &Path,
    existing: Option<&TestSourceFilter>,
) -> Option<TestSourceFilter> {
    if !is_proba_source_path(input) {
        return None;
    }
    Some(TestSourceFilter::restricting_explicit_proba(
        existing,
        &source_root_for_input(input),
        input,
    ))
}

/// Prefer package discovery's source root, otherwise use the input's parent (or `.`).
///
/// Errors are deliberately hidden here: the compiler analysis will diagnose invalid inputs.
fn source_root_for_input(input: &Path) -> PathBuf {
    match super::discover_package(input) {
        Ok(spec) if spec.source_root.as_os_str().is_empty() => input
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf(),
        Ok(spec) => spec.source_root,
        Err(_) => input
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf(),
    }
}

/// Render normal relative path components with `/` for portable source-list diagnostics.
///
/// A path outside `source_root` falls back to its own normal components, dropping root/prefix
/// components; this display text is not a path to reopen or a confinement check.
fn relative_display(source_root: &Path, path: &Path) -> String {
    let relative = path.strip_prefix(source_root).unwrap_or(path);
    let mut parts = Vec::new();
    for component in relative.components() {
        if let Component::Normal(part) = component {
            parts.push(part.to_string_lossy());
        }
    }
    parts.join("/")
}

/// Render `(none)` or at most 24 names followed by a count of omitted entries.
fn join_capped(names: &[String]) -> String {
    if names.is_empty() {
        return "(none)".to_owned();
    }
    if names.len() <= MAX_DESCENT_NAMES {
        return names.join(", ");
    }
    let shown = names[..MAX_DESCENT_NAMES].join(", ");
    format!("{shown}, +{} more", names.len() - MAX_DESCENT_NAMES)
}

#[cfg(test)]
#[path = "test_route_test.rs"]
mod test_route_test;
