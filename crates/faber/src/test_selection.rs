//! Shared selection predicates and common run options for `faber test`.
//!
//! Both the host-only command module (`commands::test`) and the device-runtime adapter
//! (`device_cli::test_cmd`) delegate filtering, focus narrowing, and shared run policy here.
//! Device-specific session, worker, and partition settings remain on the device adapter.

use proba::TestCase;
use std::path::Path;

/// Normalized selection and execution policy shared by file, package, and device-runtime routes.
///
/// Empty positive filter groups admit all cases; nonempty groups combine with AND, with OR inside
/// each group. Focus selection is applied separately before these predicates. The CLI supplies
/// validated timeouts and job counts; a plain `Default` is mainly useful to focused tests.
#[derive(Debug, Clone, Default)]
pub(crate) struct TestRunOptions {
    /// Positional and repeated positive queries combined with OR; empty imposes no query limit.
    pub(crate) filters: Vec<String>,
    /// Negative queries; any match excludes a case after the positive filters.
    pub(crate) skips: Vec<String>,
    /// Exact suite paths combined with OR; empty permits every suite.
    pub(crate) suites: Vec<String>,
    /// Exact source tags combined with OR; empty requires no tag.
    pub(crate) tags: Vec<String>,
    /// Optional exact source title restriction, independent of suite and query matching.
    pub(crate) name: Option<String>,
    /// Require whole title/display-path matches for unscoped queries instead of substrings.
    pub(crate) exact: bool,
    /// Inventory and report selection without MIR lowering or execution.
    pub(crate) list: bool,
    /// Force package-wide discovery (`--package`) even when `input` is a single source file.
    pub(crate) package_wide: bool,
    /// Stop execution after a failed or blocked case; unit failures produce a whole blocked report.
    pub(crate) fail_fast: bool,
    /// CLI `--test-timeout` wall-clock default (seconds) for cases without a
    /// per-test `temporis` modifier. `None` supplies no wall deadline. The deadline is per
    /// repetition, not per whole command, and an overrun case's process is killed.
    pub(crate) default_timeout_secs: Option<u64>,
    /// Maximum concurrent forked child processes per test unit (`>= 1`).
    pub(crate) jobs: usize,
    /// Expanded diagnostics by default, or the compact renderer requested by the CLI.
    pub(crate) diagnostic_mode: radix::services::DiagnosticMode,
    /// Optional diagnostic-language pack; `None` uses the renderer's default, not source locale.
    pub(crate) diagnostics_locale_pack: Option<radix::module::locale::LocalePack>,
}

/// Recognize the resolved focus modifier without consulting names or diagnostic locale.
fn is_solum_case(case: &TestCase) -> bool {
    case.modifiers
        .iter()
        .any(|modifier| matches!(modifier, proba::ProbaModifierView::Only))
}

/// Retain only source-focused cases in inventory order; a requested focus with no marks is empty.
#[must_use]
pub(crate) fn focused_cases(cases: &[TestCase]) -> Vec<TestCase> {
    cases
        .iter()
        .filter(|case| is_solum_case(case))
        .cloned()
        .collect()
}

/// Apply exact name/suite/tag constraints, then positive query OR and negative query exclusion.
///
/// Nonempty groups must all match; empty groups impose no restriction. Focus, source skips,
/// timeouts, and file-loading patterns are deliberately outside this predicate.
#[must_use]
pub(crate) fn case_matches_options(
    unit_path: &Path,
    case: &TestCase,
    options: &TestRunOptions,
) -> bool {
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
#[must_use]
pub(crate) fn case_query_matches(
    query: &str,
    unit_path: &Path,
    case: &TestCase,
    exact: bool,
) -> bool {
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
#[must_use]
pub(crate) fn path_query_matches(query: &str, path: &Path) -> bool {
    let query = query.replace('\\', "/");
    let path = path.to_string_lossy().replace('\\', "/");
    path == query || path.ends_with(&format!("/{query}"))
}
