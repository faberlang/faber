//! Deterministic inventory of corpus `.fab` files and suite-discovery reconciliation.
//!
//! Walks the suite filesystem independently of `corpus.toml` discovery, reconciles the two sets,
//! parses each single-file `.fab` input using the compiler's own frontmatter splitter and the
//! corpus harness's header validators, and writes deterministic `inventory.jsonl` and
//! `reconciliation.json` outputs. No target applicability filtering or Latin `roundtrip`
//! selection is applied.

#[cfg(test)]
#[path = "inventory_test.rs"]
mod tests;

use crate::{
    case_id, collect_suite_specs, header_diagnostics, push_diagnostic_token, read_suite_manifest,
    source_case_spec,
};
use radix::module::driver::{FileFrontmatter, PeeledSource, peel_raw_source};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Schema version written into every inventory JSONL row and reconciliation summary.
pub const INVENTORY_SCHEMA_VERSION: u32 = 1;

/// One deterministic JSONL inventory record describing a single corpus `.fab` input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventoryEntry {
    /// Schema version (`1`).
    pub schema: u32,
    /// Slash-separated relative path (repo-relative when inside a Git checkout, otherwise
    /// suite-relative). Primary sort key.
    pub path: String,
    /// Suite-relative slash-separated corpus identifier from `case_id`.
    pub case_id: String,
    /// SHA-256 hex digest of the raw file bytes.
    pub input_sha256: String,
    /// Resolved reader locale (`en`, `la`, etc.) from frontmatter `locale`, defaulting to `"en"`.
    pub locale: String,
    /// Section labels present in physical document order (for example `"toml"`, `"faber"`,
    /// `"faber test"`, `"license mit"`, `"latex explain"`, `"text stdout"`, `"sexp hir"`,
    /// `"lean model"`).
    pub sections: Vec<String>,
    /// Whether a Faber program body is structurally present.
    pub has_program: bool,
    /// Whether a `+++ faber test` section is present.
    pub has_test_section: bool,
    /// Whether the file has a test section and no program body.
    pub test_only: bool,
    /// Singular top-level frontmatter `diagnostic` token, if declared.
    pub declared_diagnostic: Option<String>,
    /// Plural top-level frontmatter `diagnostics` tokens, if declared.
    pub declared_diagnostics: Vec<String>,
    /// Canonical deduplicated header reject tokens from `header_diagnostics`, strictly from the
    /// source header (never backend target overrides).
    pub reject_tokens: Vec<String>,
    /// Target declared in `[build].target`, if any.
    pub bound_target: Option<String>,
    /// Per-target `[case.targets.<target>]` pins, kept separate from source `reject_tokens`.
    pub target_overrides: BTreeMap<String, TargetOverrideSummary>,
    /// Case category (with suite `[domains]` overlay when declared).
    pub category: Option<String>,
    /// Case domain (resolved from suite `[domains]` table when declared).
    pub domain: Option<String>,
    /// Whether `[case.expect].check_only` is set.
    pub check_only: bool,
    /// Value of top-level frontmatter `no_expected`, if declared.
    pub no_expected: Option<String>,
}

/// Summary of a `[case.targets.<target>]` override entry, kept separate from source header tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetOverrideSummary {
    /// Whether this target override opts into accepting the case over shared header diagnostics.
    #[serde(default)]
    pub accepts: bool,
    /// Whether this target override declares target-specific `diagnostics`.
    pub rejects: bool,
    /// Canonical deduplicated target-specific diagnostic tokens.
    pub diagnostics: Vec<String>,
    /// Whether this target override declares a target-specific `expect` table.
    pub has_expect: bool,
}

/// Deterministic reconciliation summary written to `reconciliation.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationReport {
    /// Schema version (`1`).
    pub schema: u32,
    /// Suite path label (slash-separated repo-relative when under a Git checkout).
    pub suite: String,
    /// Optional single-case filter path when `--case` was supplied.
    pub case_filter: Option<String>,
    /// Total `.fab` files found by the independent filesystem walk.
    pub filesystem_fab_count: usize,
    /// Total cases discovered by `collect_suite_specs`.
    pub discovered_case_count: usize,
    /// Total rows emitted in `inventory.jsonl`.
    pub inventoried_count: usize,
    /// Counts of inventoried entries grouped by resolved reader locale.
    pub counts_by_locale: BTreeMap<String, usize>,
    /// Number of inventoried entries with a `+++ faber test` section.
    pub with_test_section_count: usize,
    /// Number of inventoried entries that are test-only.
    pub test_only_count: usize,
    /// Explicit discrepancies between filesystem walk and suite discovery.
    pub discrepancies: Vec<InventoryDiscrepancy>,
}

/// One discrepancy recorded during reconciliation between filesystem walk and suite discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventoryDiscrepancy {
    /// Discrepancy category (`"filesystem_only"`, `"discovery_only"`, or `"non_single_file"`).
    pub kind: String,
    /// Slash-separated relative path or case id.
    pub path: String,
    /// Human-readable explanation.
    pub detail: String,
}

/// Complete output of an inventory run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InventoryOutput {
    /// Sorted inventory rows.
    pub entries: Vec<InventoryEntry>,
    /// Reconciliation summary.
    pub reconciliation: ReconciliationReport,
}

/// Build a deterministic inventory of `suite`, optionally narrowed to one exact `case_filter`.
///
/// Always performs full suite discovery via `collect_suite_specs` and an independent recursive
/// filesystem walk of the suite's `cases_dir` to reconcile the two sets.
///
/// # Errors
///
/// Fails closed if `suite` is missing or invalid, `corpus.toml` fails to parse, a path or symlink
/// escapes the suite or repository root, duplicate paths or case IDs are encountered, `--case` is
/// invalid/missing/not a single-file `.fab` case in `suite`, or any inventoried file has invalid
/// UTF-8, frontmatter, TOML, `locale`, `no_expected`, or diagnostic declarations.
pub fn run_inventory(suite: &Path, case_filter: Option<&Path>) -> Result<InventoryOutput, String> {
    let suite_abs = fs::canonicalize(suite)
        .map_err(|error| format!("cannot resolve suite {}: {error}", suite.display()))?;
    if !suite_abs.is_dir() {
        return Err(format!(
            "suite path is not a directory: {}",
            suite_abs.display()
        ));
    }
    let repo_root = find_repo_root(&suite_abs);
    let suite_manifest = read_suite_manifest(&suite_abs).map_err(|error| error.message)?;
    if suite_manifest.cases_dir.is_absolute() {
        return Err(format!(
            "cases_dir must stay relative: {}",
            suite_manifest.cases_dir.display()
        ));
    }
    if suite_manifest
        .cases_dir
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "cases_dir must not escape via '..': {}",
            suite_manifest.cases_dir.display()
        ));
    }
    let cases_root_abs =
        fs::canonicalize(suite_abs.join(&suite_manifest.cases_dir)).map_err(|error| {
            format!(
                "cannot resolve cases_dir {}: {error}",
                suite_manifest.cases_dir.display()
            )
        })?;
    if !cases_root_abs.starts_with(&suite_abs) {
        return Err(format!(
            "cases_dir escapes suite root: {} -> {}",
            suite_manifest.cases_dir.display(),
            cases_root_abs.display()
        ));
    }
    if !cases_root_abs.is_dir() {
        return Err(format!(
            "cases directory is not a directory: {}",
            cases_root_abs.display()
        ));
    }

    let discovered =
        collect_suite_specs(&suite_abs, suite_manifest).map_err(|error| error.message)?;
    let discovered_case_count = discovered.specs.len();

    let mut filesystem_files = BTreeMap::new();
    let mut visited_dirs = BTreeSet::new();
    walk_fab_files(
        &cases_root_abs,
        &cases_root_abs,
        &mut visited_dirs,
        &mut filesystem_files,
    )?;
    let filesystem_fab_count = filesystem_files.len();

    let mut discovered_single_files = BTreeMap::new();
    let mut seen_case_ids = BTreeSet::new();
    let mut seen_entry_paths = BTreeSet::new();
    let mut discrepancies = Vec::new();

    for spec in discovered.specs {
        if !spec.single_file {
            let rel = display_relative_path(&spec.input, repo_root.as_deref(), &cases_root_abs);
            discrepancies.push(InventoryDiscrepancy {
                kind: "non_single_file".to_owned(),
                path: rel,
                detail: format!("case {} is not a single-file .fab entry", spec.id),
            });
            continue;
        }
        let canonical = fs::canonicalize(&spec.input).map_err(|error| {
            format!(
                "{}: cannot resolve discovered input {}: {error}",
                spec.id,
                spec.input.display()
            )
        })?;
        if !canonical.starts_with(&cases_root_abs) {
            return Err(format!(
                "{}: discovered input escapes cases root: {}",
                spec.id,
                spec.input.display()
            ));
        }
        if !seen_case_ids.insert(spec.id.clone()) {
            return Err(format!("duplicate case_id detected: {}", spec.id));
        }
        let rel_path = display_relative_path(&canonical, repo_root.as_deref(), &cases_root_abs);
        if !seen_entry_paths.insert(rel_path.clone()) {
            return Err(format!("duplicate inventory path detected: {rel_path}"));
        }
        if discovered_single_files
            .insert(canonical.clone(), (rel_path, spec))
            .is_some()
        {
            return Err(format!(
                "duplicate discovered case path detected: {}",
                canonical.display()
            ));
        }
    }

    for (fs_path, fs_rel) in &filesystem_files {
        if !discovered_single_files.contains_key(fs_path) {
            let path = display_relative_path(fs_path, repo_root.as_deref(), &cases_root_abs);
            discrepancies.push(InventoryDiscrepancy {
                kind: "filesystem_only".to_owned(),
                path,
                detail: format!("found .fab file {fs_rel} not present in suite discovery"),
            });
        }
    }
    for (disc_path, (disc_rel, spec)) in &discovered_single_files {
        if !filesystem_files.contains_key(disc_path) {
            discrepancies.push(InventoryDiscrepancy {
                kind: "discovery_only".to_owned(),
                path: disc_rel.clone(),
                detail: format!("discovered case {} not found by filesystem walk", spec.id),
            });
        }
    }
    discrepancies.sort_by(|left, right| {
        left.kind
            .cmp(&right.kind)
            .then_with(|| left.path.cmp(&right.path))
    });

    let selected_case = match case_filter {
        Some(raw_case) => {
            let canonical = resolve_case_filter(raw_case, repo_root.as_deref(), &cases_root_abs)?;
            if !discovered_single_files.contains_key(&canonical) {
                return Err(format!(
                    "case {} is not a discovered single-file case in suite {}",
                    raw_case.display(),
                    suite_abs.display()
                ));
            }
            Some(canonical)
        }
        None => None,
    };

    let mut entries = Vec::new();
    for (canonical_path, (rel_path, spec)) in discovered_single_files {
        if let Some(target) = selected_case.as_ref()
            && &canonical_path != target
        {
            continue;
        }
        // Validate single-file spec via faber-corpus's authoritative loader as well.
        let verified_spec = source_case_spec(&canonical_path, &cases_root_abs)?;
        let entry = build_inventory_entry(
            &canonical_path,
            rel_path,
            verified_spec.id,
            spec.category,
            spec.domain,
            verified_spec.expect,
            verified_spec.targets,
        )?;
        entries.push(entry);
    }

    entries.sort_by(|left, right| left.path.cmp(&right.path));
    ensure_unique_entries(&entries)?;

    let mut counts_by_locale = BTreeMap::new();
    let mut with_test_section_count = 0usize;
    let mut test_only_count = 0usize;
    for entry in &entries {
        *counts_by_locale.entry(entry.locale.clone()).or_insert(0) += 1;
        if entry.has_test_section {
            with_test_section_count += 1;
        }
        if entry.test_only {
            test_only_count += 1;
        }
    }

    let reconciliation = ReconciliationReport {
        schema: INVENTORY_SCHEMA_VERSION,
        suite: display_relative_path(&suite_abs, repo_root.as_deref(), &suite_abs),
        case_filter: case_filter.map(slash_path),
        filesystem_fab_count,
        discovered_case_count,
        inventoried_count: entries.len(),
        counts_by_locale,
        with_test_section_count,
        test_only_count,
        discrepancies,
    };

    Ok(InventoryOutput {
        entries,
        reconciliation,
    })
}

/// Write `inventory.jsonl` and `reconciliation.json` deterministically into `out_dir`.
///
/// Creates `out_dir` if it does not exist.
///
/// # Errors
///
/// Returns an error if creating the directory, serializing JSON, or writing either file fails.
pub fn write_inventory_outputs(out_dir: &Path, output: &InventoryOutput) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| {
        format!(
            "cannot create output directory {}: {error}",
            out_dir.display()
        )
    })?;

    let mut jsonl = String::new();
    for entry in &output.entries {
        let line = serde_json::to_string(entry).map_err(|error| {
            format!("failed to serialize inventory row {}: {error}", entry.path)
        })?;
        jsonl.push_str(&line);
        jsonl.push('\n');
    }
    let inventory_path = out_dir.join("inventory.jsonl");
    fs::write(&inventory_path, jsonl)
        .map_err(|error| format!("cannot write {}: {error}", inventory_path.display()))?;

    let mut reconciliation_json = serde_json::to_string_pretty(&output.reconciliation)
        .map_err(|error| format!("failed to serialize reconciliation summary: {error}"))?;
    reconciliation_json.push('\n');
    let reconciliation_path = out_dir.join("reconciliation.json");
    fs::write(&reconciliation_path, reconciliation_json)
        .map_err(|error| format!("cannot write {}: {error}", reconciliation_path.display()))?;

    Ok(())
}

/// Verify an inventory slice has no duplicate `path` or `case_id` values.
fn ensure_unique_entries(entries: &[InventoryEntry]) -> Result<(), String> {
    let mut paths = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for entry in entries {
        if !paths.insert(entry.path.as_str()) {
            return Err(format!("duplicate inventory path: {}", entry.path));
        }
        if !ids.insert(entry.case_id.as_str()) {
            return Err(format!("duplicate inventory case_id: {}", entry.case_id));
        }
    }
    Ok(())
}

/// Resolve and validate an exact `--case` filter path against repo/suite roots.
fn resolve_case_filter(
    raw_case: &Path,
    repo_root: Option<&Path>,
    cases_root_abs: &Path,
) -> Result<PathBuf, String> {
    if raw_case.as_os_str().is_empty() {
        return Err("--case path must not be empty".to_owned());
    }
    if raw_case.is_absolute() {
        return Err(format!(
            "--case must be a relative path, got {}",
            raw_case.display()
        ));
    }
    if raw_case
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "--case path must not escape via '..': {}",
            raw_case.display()
        ));
    }
    let base = repo_root.unwrap_or(cases_root_abs);
    let candidate = base.join(raw_case);
    let canonical = fs::canonicalize(&candidate)
        .map_err(|error| format!("cannot resolve --case {}: {error}", raw_case.display()))?;
    if let Some(root) = repo_root
        && !canonical.starts_with(root)
    {
        return Err(format!(
            "--case path escapes repository root: {}",
            raw_case.display()
        ));
    }
    if !canonical.starts_with(cases_root_abs) {
        return Err(format!(
            "--case path is outside suite cases root: {}",
            raw_case.display()
        ));
    }
    if !canonical.is_file() {
        return Err(format!(
            "--case path is not a regular file: {}",
            raw_case.display()
        ));
    }
    if canonical.extension().and_then(|ext| ext.to_str()) != Some("fab") {
        return Err(format!(
            "--case path is not a .fab file: {}",
            raw_case.display()
        ));
    }
    Ok(canonical)
}

/// Recursively walk `dir` independently of suite discovery, failing closed on symlink escapes.
fn walk_fab_files(
    dir: &Path,
    cases_root_abs: &Path,
    visited_dirs: &mut BTreeSet<PathBuf>,
    out: &mut BTreeMap<PathBuf, String>,
) -> Result<(), String> {
    let canonical_dir = fs::canonicalize(dir)
        .map_err(|error| format!("cannot resolve directory {}: {error}", dir.display()))?;
    if !canonical_dir.starts_with(cases_root_abs) {
        return Err(format!("directory escapes cases root: {}", dir.display()));
    }
    if !visited_dirs.insert(canonical_dir.clone()) {
        return Ok(());
    }

    let mut entries = fs::read_dir(&canonical_dir)
        .map_err(|error| format!("cannot read directory {}: {error}", canonical_dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| {
            format!(
                "cannot iterate directory {}: {error}",
                canonical_dir.display()
            )
        })?;
    entries.sort_by_key(std::fs::DirEntry::file_name);

    for entry in entries {
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)
            .map_err(|error| format!("cannot stat {}: {error}", path.display()))?;
        let is_symlink = metadata.file_type().is_symlink();
        let resolved = if is_symlink {
            let target = fs::canonicalize(&path)
                .map_err(|error| format!("cannot resolve symlink {}: {error}", path.display()))?;
            if !target.starts_with(cases_root_abs) {
                return Err(format!(
                    "symlink escapes cases root: {} -> {}",
                    path.display(),
                    target.display()
                ));
            }
            target
        } else {
            path
        };
        let target_meta = fs::metadata(&resolved)
            .map_err(|error| format!("cannot stat {}: {error}", resolved.display()))?;
        if target_meta.is_dir() {
            walk_fab_files(&resolved, cases_root_abs, visited_dirs, out)?;
        } else if target_meta.is_file()
            && resolved.extension().and_then(|ext| ext.to_str()) == Some("fab")
        {
            let id = case_id(&resolved, cases_root_abs)?;
            out.entry(resolved).or_insert(id);
        }
    }
    Ok(())
}

/// Build one `InventoryEntry` from a canonical `.fab` file path and its verified corpus metadata.
fn build_inventory_entry(
    canonical_path: &Path,
    rel_path: String,
    id: String,
    category: Option<String>,
    domain: Option<String>,
    expect: Option<crate::RawExpected>,
    targets: BTreeMap<String, crate::TargetExpectation>,
) -> Result<InventoryEntry, String> {
    let raw_bytes = fs::read(canonical_path)
        .map_err(|error| format!("{id}: cannot read {}: {error}", canonical_path.display()))?;
    let input_sha256 = handroll::sha256_hex(&raw_bytes);
    let source = String::from_utf8(raw_bytes).map_err(|error| {
        format!(
            "{id}: file is not valid UTF-8 ({}): {error}",
            canonical_path.display()
        )
    })?;

    let peeled = peel_raw_source(&id, &source).map_err(|error| error.to_string())?;
    let locale = resolve_reader_locale(peeled.frontmatter.as_ref(), &id)?;
    let sections = extract_sections(&peeled);
    let has_program = peeled.has_program;
    let has_test_section = peeled.test.is_some();
    let test_only = peeled.test.is_some() && peeled.body.trim().is_empty();

    let (declared_diagnostic, declared_diagnostics, reject_tokens, bound_target, no_expected) =
        if let Some(frontmatter) = peeled.frontmatter.as_ref() {
            let table = frontmatter.as_table();
            let reject_tokens =
                header_diagnostics(table).map_err(|reason| format!("{id}: {reason}"))?;
            let declared_diagnostic = table
                .get("diagnostic")
                .and_then(toml::Value::as_str)
                .map(str::to_owned);
            let declared_diagnostics = table
                .get("diagnostics")
                .and_then(toml::Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(toml::Value::as_str)
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let bound_target = frontmatter.build_target().map(str::to_owned);
            let no_expected = match table.get("no_expected") {
                None => None,
                Some(toml::Value::String(value)) => Some(value.clone()),
                Some(other) => {
                    return Err(format!(
                        "{id}: frontmatter no_expected must be a string, got {other}"
                    ));
                }
            };
            (
                declared_diagnostic,
                declared_diagnostics,
                reject_tokens,
                bound_target,
                no_expected,
            )
        } else {
            (None, Vec::new(), Vec::new(), None, None)
        };

    let mut target_overrides = BTreeMap::new();
    for (target_name, pin) in targets {
        if pin.accepts && pin.rejects {
            return Err(format!(
                "{id}: {target_name} accepts conflicts with diagnostics"
            ));
        }
        let mut diagnostics = Vec::new();
        if pin.rejects {
            if pin.reject_tokens.is_empty() {
                return Err(format!("{id}: {target_name} diagnostics must be non-empty"));
            }
            for token in &pin.reject_tokens {
                push_diagnostic_token(&mut diagnostics, token, "diagnostics entries")
                    .map_err(|reason| format!("{id}: {target_name}: {reason}"))?;
            }
        }
        target_overrides.insert(
            target_name,
            TargetOverrideSummary {
                accepts: pin.accepts,
                rejects: pin.rejects,
                diagnostics,
                has_expect: pin.expect.is_some(),
            },
        );
    }

    let check_only = expect.and_then(|value| value.check_only).unwrap_or(false);

    Ok(InventoryEntry {
        schema: INVENTORY_SCHEMA_VERSION,
        path: rel_path,
        case_id: id,
        input_sha256,
        locale,
        sections,
        has_program,
        has_test_section,
        test_only,
        declared_diagnostic,
        declared_diagnostics,
        reject_tokens,
        bound_target,
        target_overrides,
        category,
        domain,
        check_only,
        no_expected,
    })
}

/// Resolve reader locale from frontmatter with default `"en"`.
///
/// Rejects non-string or empty `locale` values and never inherits Latin `roundtrip` selection.
fn resolve_reader_locale(
    frontmatter: Option<&FileFrontmatter>,
    label: &str,
) -> Result<String, String> {
    match frontmatter.and_then(FileFrontmatter::locale_result) {
        None => Ok("en".to_owned()),
        Some(Ok(raw)) if !raw.trim().is_empty() => Ok(raw.to_owned()),
        Some(Ok(_)) => Err(format!("{label}: frontmatter locale must not be empty")),
        Some(Err(())) => Err(format!("{label}: frontmatter locale must be a string")),
    }
}

/// Return section labels in physical document order.
fn extract_sections(peeled: &PeeledSource<'_>) -> Vec<String> {
    let mut ordered: Vec<(u32, u8, String)> = Vec::new();
    if peeled.frontmatter.is_some() {
        ordered.push((0, 0, "toml".to_owned()));
    }
    if peeled.has_program {
        ordered.push((peeled.body_byte_offset, 1, "faber".to_owned()));
    }
    if let Some(test) = peeled.test {
        ordered.push((test.byte_offset, 2, "faber test".to_owned()));
    }
    for section in &peeled.sections {
        let label = if section.name.is_empty() {
            section.format.to_owned()
        } else {
            format!("{} {}", section.format, section.name)
        };
        ordered.push((section.byte_offset, 3, label));
    }
    ordered.sort_by_key(|(offset, rank, _)| (*offset, *rank));
    ordered.into_iter().map(|(_, _, label)| label).collect()
}

/// Locate the nearest enclosing Git checkout root, if any.
fn find_repo_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join(".git").exists())
        .map(Path::to_path_buf)
}

/// Format `path` relative to `repo_root` when present, otherwise relative to `fallback_root`.
fn display_relative_path(path: &Path, repo_root: Option<&Path>, fallback_root: &Path) -> String {
    if let Some(root) = repo_root
        && let Ok(relative) = path.strip_prefix(root)
    {
        return slash_path(relative);
    }
    if let Ok(relative) = path.strip_prefix(fallback_root) {
        return slash_path(relative);
    }
    slash_path(path)
}

/// Format a path with forward slashes for cross-platform determinism.
fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}
