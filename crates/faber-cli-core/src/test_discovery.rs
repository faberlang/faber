//! Shared parse-only test discovery, scoping, and standalone file routing for `faber test`.
//!
//! Both the host-only command module (`commands::test`) and the device-runtime adapter
//! (`device_cli::test_cmd`) delegate scope selection, parse-only package listing, standalone
//! `--no-package` discovery, and the in-memory `+++ faber test` section merge fallback here.
//! Cache hooks remain at the command invocation boundary and device sessions stay on the adapter.

use crate::package;
use crate::test_report::RunMetadata;
use crate::test_selection::{TestRunOptions, case_matches_options, focused_cases};
use proba::{
    CaseOutcome, CaseResult, ProbaReport, TestCase, has_solum_cases, inventory_parsed_cases,
};
use radix::module::diagnostics::Diagnostic;
use radix::module::driver::Config;
use radix::program::analyze::{AnalyzedProgram, TestDiscoveryScope};
use radix::program::test_list::ParsedTestInventory;
use radix::program::test_source_filter::TestSourceFilter;
use std::path::Path;

/// Select single-file closure scoping for a named source file unless `--package` forced
/// package-wide mode.
#[must_use]
pub(crate) fn effective_test_scope(input: &Path, package_wide: bool) -> TestDiscoveryScope {
    if !package_wide && input.is_file() && input.file_name().is_none_or(|name| name != "faber.toml")
    {
        TestDiscoveryScope::SingleFile
    } else {
        TestDiscoveryScope::PackageWide
    }
}

/// True when `--include` was given and no analyzed unit is a `*.proba` file.
///
/// Include filters only `*.proba` at load; product `.fab` units stay in the
/// graph. A no-match include must not run those leftover inline tests.
#[must_use]
pub(crate) fn unmatched_include_filter<I, P>(include: &[String], unit_paths: I) -> bool
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    !include.is_empty()
        && !unit_paths
            .into_iter()
            .any(|path| radix::program::source_files::is_proba_source_path(path.as_ref()))
}

/// Build inventory-only results in selection order without running cases or reading a clock.
///
/// Internally these use skipped outcomes with a listing reason and no observations. Renderers
/// use the separate list flag to print paths or `listed` status rather than execution results.
#[must_use]
pub(crate) fn list_report(unit_path: &Path, cases: &[TestCase]) -> ProbaReport {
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

/// Inventory, focus-narrow, and filter parsed test units for `--list` without running semantics
/// or MIR passes.
///
/// Returns `(report, unmatched_include, metadata)`. When `--include` matched no `*.proba` unit,
/// returns an empty report with `unmatched_include = true` so inline `.fab` tests cannot silently
/// widen the listing.
#[must_use]
pub(crate) fn collect_listed_inventory_report(
    inventory: &ParsedTestInventory,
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

/// Enumerate `--list` cases directly from parsed AST units without semantic or MIR passes.
///
/// # Errors
/// Returns discovery, manifest, I/O, frontmatter, locale, or lex/parse diagnostics.
pub(crate) fn list_package_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    proba_filter: Option<&TestSourceFilter>,
    focused: bool,
) -> Result<(ProbaReport, bool, RunMetadata), Vec<Diagnostic>> {
    let scope = effective_test_scope(input, options.package_wide);
    let inventory = package::discover_package_tests_parse_only(config, input, proba_filter, scope)?;
    Ok(collect_listed_inventory_report(
        &inventory,
        options,
        proba_filter,
        focused,
    ))
}

/// List or execute one standalone `--no-package` file (including any `+++ faber test` section)
/// via a manifest-less single-file spec without discovering or reading any `faber.toml`.
///
/// When `options.list` is set, only parse-only discovery runs and `run_analyzed` is never invoked.
/// Otherwise the file is analyzed without manifest discovery and handed to `run_analyzed` with
/// [`TestDiscoveryScope::SingleFile`].
///
/// # Errors
/// Returns the error produced by `map_diagnostics` on discovery/analysis failure, or any error
/// returned by `run_analyzed`.
pub(crate) fn run_no_package_file_with_options<E, M, R>(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    focused: bool,
    map_diagnostics: M,
    run_analyzed: R,
) -> Result<(ProbaReport, RunMetadata), E>
where
    M: FnOnce(&[Diagnostic]) -> E,
    R: FnOnce(AnalyzedProgram, TestDiscoveryScope) -> Result<(ProbaReport, bool, RunMetadata), E>,
{
    if options.list {
        let inventory = package::discover_no_package_tests_parse_only(config, input)
            .map_err(|diagnostics| map_diagnostics(&diagnostics))?;
        let (report, _, metadata) =
            collect_listed_inventory_report(&inventory, options, None, focused);
        return Ok((report, metadata));
    }
    let package = package::analyze_no_package_for_tests(config, input)
        .map_err(|diagnostics| map_diagnostics(&diagnostics))?;
    let (report, _, metadata) = run_analyzed(package, TestDiscoveryScope::SingleFile)?;
    Ok((report, metadata))
}

/// Merge a non-file in-memory document's program body and `+++ faber test` section into one source.
///
/// Exclusively for in-memory sources (`run_source_with_options`); real files always go through
/// [`run_no_package_file_with_options`].
#[cfg(test)]
#[must_use]
pub(crate) fn merge_in_memory_test_section(source: &str) -> Option<String> {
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
