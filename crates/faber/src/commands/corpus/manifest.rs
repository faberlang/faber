//! Unified multi-target corpus case manifest built from the production fixture loader.
//!
//! Discovers and parses each fixture once into a `CaseSpec`, gives it a stable ordered identity
//! (`index`, `id`, and content `fingerprint`), separates the target-neutral shared
//! `BehaviorDiagnostic` from every official per-target `TargetContract`, and resolves each
//! requested target independently through the production `resolve_case` function.
//!
//! This module is the reusable coordinator input for multi-target execution without altering the
//! existing `faber corpus` command, target executors, or CI policy.

#[cfg(test)]
#[path = "manifest_test.rs"]
mod manifest_test;

use super::fixture::Fixture;
use super::selection;
use super::{
    CASE_TIMEOUT_SECS, Case, CaseSpec, FileOracle, GroupExpectation, Outcome, SuiteError,
    case_fingerprint, collect_suite_specs, read_suite_manifest, resolve_case, resolve_program_args,
    runs_program_in_memory, single_case_spec, validate_suite_target_name,
};
use faber_cli::exit_status;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::time::Duration;

/// Expected process exit policy for either the shared behavior probe or a target contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum ExitExpectation {
    /// Exit status must match this exact code.
    Exact(i32),
    /// Any unsuccessful exit status (nonzero code or signal) satisfies the oracle.
    NonZero,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ExitExpectation {
    pub(super) fn from_flags(exit: i32, exit_nonzero: bool) -> Self {
        if exit_nonzero {
            Self::NonZero
        } else {
            Self::Exact(exit)
        }
    }

    /// True only when the oracle expects status zero, which keeps exact stderr comparison active.
    pub(super) fn expects_clean_exit(self) -> bool {
        matches!(self, Self::Exact(0))
    }

    /// Match an observed process exit status against this expectation.
    pub(super) fn matches_status(self, status: &ExitStatus) -> bool {
        match self {
            Self::NonZero => !status.success(),
            Self::Exact(code) => status.code() == Some(code),
        }
    }
}

/// Target-resolved outcome classification matching the production corpus runner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum ResolvedOutcome {
    Pass,
    Rejects,
    NotApplicable,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ResolvedOutcome {
    pub(super) fn from_outcome(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Pass => Self::Pass,
            Outcome::Rejects => Self::Rejects,
            Outcome::NotApplicable => Self::NotApplicable,
        }
    }

    pub(super) fn is_judged(self) -> bool {
        !matches!(self, Self::NotApplicable)
    }
}

/// Resolved target applicability, accounting for device-only fixtures when queried per device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum TargetApplicability<'a> {
    Applicable,
    NotApplicable { reason: Option<&'a str> },
}

/// Classification of the target-neutral shared behavior probe for one fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum BehaviorStatus {
    /// Fixture defines a target-neutral program behavior under its shared oracle.
    Runnable,
    /// Fixture declares a shared header `diagnostics` reject oracle.
    SharedReject,
    /// Fixture contains only a `+++ faber test` section and no standalone program.
    TestOnly,
    /// Fixture declares `no_expected = "needs-device"`.
    NeedsDevice,
    /// Fixture declares a source `[build].target` binding.
    TargetBound,
}

/// Target-neutral shared behavior diagnostic derived from a fixture's un-overridden inputs.
///
/// Kept strictly separate from `TargetContract` so per-target overrides (or target-only
/// diagnostics) never overwrite the shared probe, and the shared probe never replaces official
/// target verdicts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct BehaviorDiagnostic {
    pub(super) status: BehaviorStatus,
    pub(super) stdin: Option<Fixture>,
    pub(super) stdout: Option<Fixture>,
    pub(super) stderr: Option<Fixture>,
    pub(super) stdout_contains: Option<String>,
    pub(super) stderr_contains: Vec<String>,
    pub(super) exit: ExitExpectation,
    pub(super) files: Vec<FileOracle>,
    pub(super) args: Vec<String>,
    pub(super) diagnostics: Vec<String>,
    pub(super) check_only: bool,
}

impl BehaviorDiagnostic {
    #[cfg_attr(not(test), allow(dead_code))]
    fn from_spec(spec: &CaseSpec) -> Self {
        let status = if !spec.diagnostics.is_empty() {
            BehaviorStatus::SharedReject
        } else if spec.bound_target.is_some() {
            BehaviorStatus::TargetBound
        } else if spec.sections.test_only {
            BehaviorStatus::TestOnly
        } else if spec.needs_device_only {
            BehaviorStatus::NeedsDevice
        } else {
            BehaviorStatus::Runnable
        };
        let base = spec.expect.as_ref();
        let exit = ExitExpectation::from_flags(
            base.and_then(|item| item.exit).unwrap_or(0),
            base.and_then(|item| item.exit_nonzero).unwrap_or(false),
        );
        let files = base
            .and_then(|item| item.files.clone())
            .map(|mut items| {
                for oracle in &mut items {
                    oracle.sha256.make_ascii_lowercase();
                }
                items
            })
            .unwrap_or_default();
        Self {
            status,
            stdin: spec.sections.stdin.clone(),
            stdout: spec.sections.stdout.clone(),
            stderr: spec.sections.stderr.clone(),
            stdout_contains: base.and_then(|item| item.stdout_contains.clone()),
            stderr_contains: base
                .map(|item| item.stderr_contains.clone())
                .unwrap_or_default(),
            exit,
            files,
            args: spec.args.clone(),
            diagnostics: spec.diagnostics.clone(),
            check_only: base.and_then(|item| item.check_only).unwrap_or(false),
        }
    }
}

/// Official, independently resolved execution and oracle contract for one `(fixture, target)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct TargetContract {
    pub(super) target: String,
    pub(super) outcome: ResolvedOutcome,
    pub(super) reason: Option<String>,
    pub(super) phase: Option<String>,
    pub(super) group_declared_noop: bool,
    /// True when the fixture explicitly declared `[targets.<target>]` / `[case.targets.<target>]`.
    pub(super) from_target_override: bool,
    /// True when invocation settings were inherited from the `interpreter` pin.
    pub(super) inherited_from_interpreter: bool,
    pub(super) needs_device_only: bool,
    pub(super) device_mode: Option<crate::cli::DeviceMode>,
    pub(super) engine: Option<String>,
    pub(super) threads: Option<Vec<u32>>,
    pub(super) args: Vec<String>,
    pub(super) working_dir: PathBuf,
    pub(super) stdin: Option<Fixture>,
    pub(super) stdout: Option<Fixture>,
    pub(super) stderr: Option<Fixture>,
    pub(super) stdout_contains: Option<String>,
    pub(super) stderr_contains: Vec<String>,
    pub(super) files: Vec<FileOracle>,
    pub(super) exit: ExitExpectation,
    pub(super) check_only: bool,
    pub(super) implicit_library: bool,
    pub(super) run_tests: bool,
    pub(super) reject_tokens: Vec<String>,
    pub(super) run_timeout: Duration,
    pub(super) setup_timeout: Duration,
}

#[cfg_attr(not(test), allow(dead_code))]
impl TargetContract {
    /// Convert a production-resolved `Case` into an owned target contract.
    fn from_case(
        target: &str,
        case: Case,
        from_target_override: bool,
        inherited_from_interpreter: bool,
    ) -> Self {
        let outcome = ResolvedOutcome::from_outcome(case.target.outcome);
        let run_tests = case.has_tests
            && matches!(outcome, ResolvedOutcome::Pass)
            && runs_program_in_memory(target);
        let setup_timeout = case.timeout.max(Duration::from_secs(CASE_TIMEOUT_SECS));
        let (exit, stdout, stderr, stdout_contains, stderr_contains, check_only) = match case.expect
        {
            Some(expected) => (
                ExitExpectation::from_flags(expected.exit, expected.exit_nonzero),
                expected.stdout,
                expected.stderr,
                expected.stdout_contains,
                expected.stderr_contains,
                expected.check_only,
            ),
            None => (
                ExitExpectation::Exact(0),
                None,
                None,
                None,
                Vec::new(),
                false,
            ),
        };
        Self {
            target: target.to_owned(),
            outcome,
            reason: case.target.reason,
            phase: case.target.phase,
            group_declared_noop: case.target.group_declared_noop,
            from_target_override,
            inherited_from_interpreter,
            needs_device_only: case.needs_device_only,
            device_mode: case.target.device_mode,
            engine: case.target.engine,
            threads: case.target.threads,
            args: case.args,
            working_dir: case.dir,
            stdin: case.stdin,
            stdout,
            stderr,
            stdout_contains,
            stderr_contains,
            files: case.file_oracles,
            exit,
            check_only,
            implicit_library: case.implicit_library,
            run_tests,
            reject_tokens: case.target.reject_tokens,
            run_timeout: case.timeout,
            setup_timeout,
        }
    }

    /// Static applicability without considering runtime device selection.
    pub(super) fn applicability(&self) -> TargetApplicability<'_> {
        if self.outcome.is_judged() {
            TargetApplicability::Applicable
        } else {
            TargetApplicability::NotApplicable {
                reason: self.reason.as_deref(),
            }
        }
    }

    /// Applicability when running on a specific device (matching `clif-jit` and external CPU lanes).
    pub(super) fn applicability_on_device(&self, device: &str) -> TargetApplicability<'_> {
        if !self.outcome.is_judged() {
            TargetApplicability::NotApplicable {
                reason: self.reason.as_deref(),
            }
        } else if self.needs_device_only && device == "cpu" {
            TargetApplicability::NotApplicable {
                reason: Some("no_expected = needs-device on cpu"),
            }
        } else {
            TargetApplicability::Applicable
        }
    }

    /// Resolve `{file:<path>}` placeholders inside `output_dir`.
    pub(super) fn resolve_args(&self, output_dir: Option<&Path>) -> Vec<String> {
        resolve_program_args(&self.args, &self.files, output_dir)
    }
}

/// One fixture entry in the ordered multi-target case manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ManifestCase {
    /// Deterministic 0-based position in the ordered manifest.
    pub(super) index: usize,
    /// Stable fixture identity matching `Case::id`.
    pub(super) id: String,
    /// SHA-256 content identity of the input file or sorted directory tree.
    pub(super) fingerprint: Option<String>,
    pub(super) category: Option<String>,
    pub(super) domain: Option<String>,
    pub(super) input: PathBuf,
    pub(super) working_dir: PathBuf,
    pub(super) has_tests: bool,
    pub(super) test_only: bool,
    pub(super) needs_device_only: bool,
    /// Target-neutral behavioral diagnostic, kept separate from official target contracts.
    pub(super) behavior: BehaviorDiagnostic,
    /// Independently resolved official target contracts keyed by target name.
    pub(super) targets: BTreeMap<String, TargetContract>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ManifestCase {
    pub(super) fn target(&self, name: &str) -> Option<&TargetContract> {
        self.targets.get(name)
    }
}

/// Ordered multi-target case manifest ready for consumption by an execution coordinator.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CaseManifestSet {
    /// Requested targets in validated caller order.
    pub(super) targets: Vec<String>,
    /// Ordered fixtures with independent per-target contracts.
    pub(super) cases: Vec<ManifestCase>,
    /// Suite `[domains]` partition when loaded from a suite manifest.
    pub(super) domains: Option<selection::DomainTable>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl CaseManifestSet {
    pub(super) fn len(&self) -> usize {
        self.cases.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.cases.is_empty()
    }

    pub(super) fn case(&self, id: &str) -> Option<&ManifestCase> {
        self.cases.iter().find(|case| case.id == id)
    }
}

/// Validate that the target list is non-empty and free of duplicates.
#[cfg_attr(not(test), allow(dead_code))]
fn validate_target_list(targets: &[&str]) -> Result<Vec<String>, SuiteError> {
    if targets.is_empty() {
        return Err(SuiteError::with_status(
            exit_status::USAGE,
            "case manifest requires at least one target".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(targets.len());
    for &target in targets {
        if !seen.insert(target) {
            return Err(SuiteError::with_status(
                exit_status::USAGE,
                format!("duplicate target {target:?} in case manifest"),
            ));
        }
        out.push(target.to_owned());
    }
    Ok(out)
}

/// Return whether `target` inherits invocation settings from the `interpreter` pin.
#[cfg_attr(not(test), allow(dead_code))]
fn inherits_from_interpreter(spec: &CaseSpec, target: &str) -> bool {
    let Some(interpreter_pin) = spec.targets.get("interpreter") else {
        return false;
    };
    let target_pin = spec.targets.get(target);
    if target == "clif-jit" && target_pin.is_none() {
        return true;
    }
    if matches!(
        target,
        "interpreter" | "clif-jit" | "rust" | "canonical" | "roundtrip" | "mir"
    ) {
        return false;
    }
    if interpreter_pin.engine.as_deref() != Some("cpu") {
        return false;
    }
    let inherits_engine = target_pin.is_none_or(|pin| pin.engine.is_none());
    let inherits_threads =
        target_pin.is_none_or(|pin| pin.threads.is_none()) && interpreter_pin.threads.is_some();
    inherits_engine || inherits_threads
}

/// Build one ordered manifest entry from a parsed `CaseSpec`, resolving every requested target
/// independently via the production `resolve_case` function.
///
/// # Errors
///
/// Returns the first resolution error emitted by `resolve_case` for any requested target.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn resolve_case_entry(
    index: usize,
    spec: &CaseSpec,
    targets: &[&str],
    expectations: &BTreeMap<String, BTreeMap<String, GroupExpectation>>,
    suite_group: Option<&str>,
) -> Result<ManifestCase, String> {
    let behavior = BehaviorDiagnostic::from_spec(spec);
    let fingerprint = case_fingerprint(&spec.input);
    let mut resolved_targets = BTreeMap::new();
    for &target in targets {
        let from_target_override = spec.targets.contains_key(target);
        let inherited = inherits_from_interpreter(spec, target);
        let case = resolve_case(spec.clone(), target, expectations, suite_group)?;
        resolved_targets.insert(
            target.to_owned(),
            TargetContract::from_case(target, case, from_target_override, inherited),
        );
    }
    Ok(ManifestCase {
        index,
        id: spec.id.clone(),
        fingerprint,
        category: spec.category.clone(),
        domain: spec.domain.clone(),
        input: spec.input.clone(),
        working_dir: spec.dir.clone(),
        has_tests: spec.sections.has_tests,
        test_only: spec.sections.test_only,
        needs_device_only: spec.needs_device_only,
        behavior,
        targets: resolved_targets,
    })
}

/// Load a corpus suite once and resolve an ordered multi-target `CaseManifestSet`.
///
/// Discovery, manifest parsing, input section reading, JSON golden validation, and domain tagging
/// happen once per fixture regardless of how many targets are requested.
///
/// # Errors
///
/// Returns `SuiteError` for invalid/missing suite configuration, unknown/duplicate/empty targets,
/// invalid selectors, or any per-target case resolution failure.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn load_suite_manifest(
    root: &Path,
    targets: &[&str],
    selectors: &selection::Selectors,
) -> Result<CaseManifestSet, SuiteError> {
    let target_list = validate_target_list(targets)?;
    let suite = read_suite_manifest(root)?;
    for target in &target_list {
        validate_suite_target_name(&suite.targets, target)?;
    }
    let discovered = collect_suite_specs(root, suite)?;
    let tags: Vec<selection::CaseTags<'_>> = discovered
        .specs
        .iter()
        .map(|spec| selection::CaseTags {
            id: &spec.id,
            domain: spec.domain.as_deref(),
            category: spec.category.as_deref(),
        })
        .collect();
    let selected_indices = selection::select_indices(&tags, discovered.domains.as_ref(), selectors)
        .map_err(|error| match error {
            selection::SelectionError::Usage(message)
            | selection::SelectionError::Empty(message) => {
                SuiteError::with_status(exit_status::USAGE, message)
            }
        })?;
    let suite_group = discovered.group.as_deref();
    let mut cases = Vec::with_capacity(selected_indices.len());
    for (index, spec_index) in selected_indices.into_iter().enumerate() {
        let spec = &discovered.specs[spec_index];
        cases.push(resolve_case_entry(
            index,
            spec,
            targets,
            &discovered.expectations,
            suite_group,
        )?);
    }
    Ok(CaseManifestSet {
        targets: target_list,
        cases,
        domains: discovered.domains,
    })
}

/// Load a bare `.fab` file or package directory once into a multi-target `CaseManifestSet`.
///
/// # Errors
///
/// Returns `SuiteError` for empty/duplicate targets, missing/unreadable input, or any per-target
/// case resolution failure.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn load_single_manifest(
    input: &Path,
    targets: &[&str],
) -> Result<CaseManifestSet, SuiteError> {
    let target_list = validate_target_list(targets)?;
    let spec = single_case_spec(input)?;
    let entry = resolve_case_entry(0, &spec, targets, &BTreeMap::new(), None)?;
    Ok(CaseManifestSet {
        targets: target_list,
        cases: vec![entry],
        domains: None,
    })
}
