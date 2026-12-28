//! Inventory, selection, planning, and reporting of Faber `proba` cases.
//!
//! HIR test metadata becomes an owned inventory. Selected cases are handed, one attempt at a time,
//! to a [`CaseExecutor`] supplied by the product layer, and each attempt's outcome becomes a report
//! row with captured console output. This crate runs no code itself: parsing and semantic analysis
//! belong to the module/program layers, lowering and validation to the MIR crates, and execution to
//! the executor (`faber test` runs each case on the Cranelift JIT in its own process). Package
//! discovery/linking, CLI rendering, and exit status live outside this crate.
//!
//! Inventory requires the HIR's matching interner, not necessarily a fully analyzed module. Case
//! order is preserved.
//!
//! Invalid execution modifiers and wall-clock timeouts fail closed. An attempt the executor
//! refuses to run (a shape the backend declines, a missing function) is blocked, never passed.
//! Strict expected failures invert ordinary body failures, not blocked or timed-out attempts.
//! Source skips remain skips even when `include_ignored` is enabled. Repetitions produce one row,
//! retaining only the last attempted execution's output.
//!
//! Executor output is captured, not printed or rendered as compiler diagnostics here. Capture is
//! not a sandbox: a body may perform filesystem, process, or other external effects.

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;

use radix::hir::{DefId, HirItemKind, HirModule, HirTestMetadata, HirTestModifier};
use radix::lexer::Interner;
use radix::module::syntax::{
    DescribeDecl, Program, StmtKind, TestCase as AstTestCase, TestModifier,
};
use std::path::{Path, PathBuf};
use std::time::Duration;
/// Conjunctive, case-sensitive language-level filters supplied by the package or CLI layer.
///
/// `None` disables a field's constraint; the default leaves all three unconstrained. Values
/// are matched byte-for-byte, without globbing or path normalization. Focus-only selection
/// and the separate harness filter still apply even when all fields are `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TestSelection {
    /// Exact case name to keep, independent of its suite; `None` accepts every name.
    /// An empty string matches only an empty name.
    pub name: Option<String>,

    /// Exact slash-joined suite path to keep, not a subtree prefix.
    /// `None` accepts every suite; an empty string selects top-level cases.
    pub suite: Option<String>,

    /// Require at least one `Tag` modifier with this exact value; `None` accepts untagged cases.
    /// An empty string requires an explicitly empty tag.
    pub tag: Option<String>,
}

/// Owned test metadata for one synthetic HIR function, without its executable body.
///
/// Strings no longer depend on the interner, but the definition ID and span still belong to
/// the originating module. Names and display paths are not checked for uniqueness. Constructing
/// this value does not prove that the case can be lowered, selected, or executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCase {
    /// Original module-local HIR definition ID of the synthetic test function.
    /// Linked MIR requires a separate identity map; this is not a MIR function ID.
    pub def_id: DefId,
    /// Resolved display name from `proba "…"`, without the enclosing suite path.
    pub name: String,
    /// Nested `probandum` names joined with `/`, empty for a top-level case.
    /// This is display metadata, not a normalized filesystem path.
    pub suite_path: String,
    /// Source byte range copied from test metadata, interpreted in the originating source unit.
    pub span: radix::lexer::Span,
    /// Resolved modifiers in metadata order; empty means no modifiers.
    /// Inventory preserves values, including unsupported or invalid execution requests.
    pub modifiers: Vec<ProbaModifierView>,
}

/// Interner-independent test modifiers used for selection, skips, and execution planning.
///
/// Payloads are copied unchanged from HIR. Inventory performs no range checks or deduplication;
/// execution validates positive timeouts/counts and rejects unsupported scheduling requests.
/// Selection and source skips run first and may prevent execution planning entirely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbaModifierView {
    /// Require each attempted body to fail: a clean completion fails the case.
    /// A body that aborts or traps satisfies this marker; a refused attempt (missing function,
    /// declined shape) and a timeout do not.
    MustFail,

    /// Skip without executing, carrying the authored reason (which may be empty).
    Skip(String),
    /// Defer without executing, carrying the authored reason (which may be empty).
    Defer(String),
    /// Focus marker: if any case in the supplied batch has it, nonfocused cases are filtered out.
    Only,
    /// Exact tag value used by selection; empty tags are preserved and multiple tags are allowed.
    Tag(String),
    /// Wall-clock timeout in seconds for each attempt, overriding the caller's default.
    /// Nonpositive values fail execution planning; the last valid value wins if repeated.
    Timeout(i64),
    /// Benchmark request, currently rejected as a failed case before the body runs.
    Benchmark,
    /// Total number of attempts, not extra retries; execution stops on the first non-pass.
    /// Nonpositive values fail execution planning; the last valid count wins if repeated.
    Repeat(i64),
    /// Flaky-retry request with its original count, currently rejected regardless of count.
    Flaky(i64),
    /// Exact environment or OS name required to run; a mismatch skips the case.
    /// The last value wins if repeated; no process environment variable is consulted.
    OnlyIn(String),
}

/// Verdict for a reported case after filtering, planning, and optional execution.
///
/// Planning can fail without running a body, and runtime capability refusals can block after
/// partial execution. These verdicts do not by themselves prove whether output or effects occurred.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaseOutcome {
    /// Every requested attempt satisfied the case's normal or expected-failure contract.
    Passed,
    /// Invalid execution plan, unexpected body result, caught unwind, or execution-limit stop.
    Failed {
        /// Human-readable detail, not a stable diagnostic identity; may be empty for empty errors.
        message: String,
    },
    /// Execution could not establish a verdict because an identity, backend, or setup
    /// capability was unavailable. This is not an assertion failure or a successful skip.
    Blocked {
        /// Human-readable missing-capability or setup detail, preserved from the failing route.
        reason: String,
    },
    /// Body was not executed because of selection, source skip, or an environment mismatch.
    Skipped {
        /// Human-readable explanation of the first applicable skip condition.
        reason: String,
    },
}

/// Report row for one case, with the output of its last attempt.
///
/// Repetition does not accumulate output: the first non-pass, or the final successful
/// attempt, supplies this row. Constructors accept caller-provided identities without checking
/// that the name, path, and outcome correspond to compiler data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseResult {
    /// Source-unit label supplied by the caller, with no canonicalization or existence check.
    /// Empty for execution APIs that have no source-path argument.
    pub unit_path: PathBuf,
    /// Case display name, without its suite or source-unit label.
    pub name: String,
    /// Slash-joined suite names; empty for a top-level case.
    pub suite_path: String,
    /// Planning or execution verdict; see [`CaseOutcome`] for failure versus blocking.
    pub outcome: CaseOutcome,
    /// Buffered stdout entries, followed by any nonempty unfinished stdout fragment.
    /// Entries need not correspond to physical lines: raw writes may contain embedded newlines.
    /// Empty means no captured stdout, not necessarily that the body never ran.
    pub stdout: Vec<String>,
    /// Buffered stderr diagnostic entries, without added newline characters.
    pub stderr: Vec<String>,
}

/// One attempt's captured data, before the caller attaches source and display identity.
#[derive(Debug)]
struct CaseExecution {
    outcome: CaseOutcome,
    stdout: Vec<String>,
    stderr: Vec<String>,
}

impl CaseExecution {
    /// Preserve a planning/setup verdict that ran nothing.
    fn without_output(outcome: CaseOutcome) -> Self {
        Self {
            outcome,
            stdout: Vec::new(),
            stderr: Vec::new(),
        }
    }
}

impl CaseResult {
    /// Construct a row from caller-owned identity and verdict, without running anything.
    ///
    /// Output vectors are empty. Paths and names are stored verbatim;
    /// an empty unit path or suite is permitted and the outcome is not validated.
    #[must_use]
    pub fn reported(
        unit_path: PathBuf,
        name: String,
        suite_path: String,
        outcome: CaseOutcome,
    ) -> Self {
        Self {
            unit_path,
            name,
            suite_path,
            outcome,
            stdout: Vec::new(),
            stderr: Vec::new(),
        }
    }

    /// Return `suite/name`, or just `name` when the suite is empty, without the source-unit path.
    ///
    /// No escaping or normalization is applied, so this display string is not a unique case key.
    #[must_use]
    pub fn display_path(&self) -> String {
        join_suite_path(&self.suite_path, &self.name)
    }
}

/// Share display-path construction between reporting and harness filtering so they agree.
fn join_suite_path(suite_path: &str, name: &str) -> String {
    if suite_path.is_empty() {
        name.to_owned()
    } else {
        format!("{suite_path}/{name}")
    }
}

/// Attach inventory identity to a skip without running anything.
fn skipped_result(unit_path: &Path, case: &TestCase, reason: String) -> CaseResult {
    CaseResult::reported(
        unit_path.to_path_buf(),
        case.name.clone(),
        case.suite_path.clone(),
        CaseOutcome::Skipped { reason },
    )
}

/// Ordered case rows from one run, or from batches explicitly combined by a caller.
///
/// Counters inspect row verdicts, not repetition counts. The default is an empty, unsuccessful
/// report; a nonempty all-skipped report is successful. Rows remain publicly editable.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProbaReport {
    /// Rows in supplied case order after filtering. Unmatched harness cases are always absent;
    /// language-selection mismatches are absent unless `include_ignored` requests skip rows.
    /// Empty means nothing was reported, not a passing run.
    pub results: Vec<CaseResult>,
}

impl ProbaReport {
    /// Count rows that passed, including satisfied expected failures; empty reports yield zero.
    #[must_use]
    pub fn passed(&self) -> usize {
        self.results
            .iter()
            .filter(|r| matches!(r.outcome, CaseOutcome::Passed))
            .count()
    }

    /// Count failed rows, excluding blocked and skipped cases; empty reports yield zero.
    #[must_use]
    pub fn failed(&self) -> usize {
        self.results
            .iter()
            .filter(|r| matches!(r.outcome, CaseOutcome::Failed { .. }))
            .count()
    }

    /// Count reported skip rows, not cases omitted by filters; empty reports yield zero.
    #[must_use]
    pub fn skipped(&self) -> usize {
        self.results
            .iter()
            .filter(|r| matches!(r.outcome, CaseOutcome::Skipped { .. }))
            .count()
    }

    /// Count capability/identity-blocked rows separately from failures; empty reports yield zero.
    #[must_use]
    pub fn blocked(&self) -> usize {
        self.results
            .iter()
            .filter(|r| matches!(r.outcome, CaseOutcome::Blocked { .. }))
            .count()
    }

    /// Whether at least one row is present and no row failed or was blocked.
    ///
    /// All-skipped reports succeed, including selection-skip rows added by `include_ignored`;
    /// this is not proof that a body ran. Empty reports fail. Any blocked case fails closed,
    /// whether it was blocked before execution or after encountering an unsupported operation.
    #[must_use]
    pub fn success(&self) -> bool {
        !self.results.is_empty() && self.failed() == 0 && self.blocked() == 0
    }
}

/// Copy test metadata from top-level HIR function items in their existing item order.
///
/// Supply the interner that owns every symbol in `hir`. Functions without test metadata and
/// nonfunction items are ignored; no body traversal, semantic analysis, modifier validation,
/// or lowering occurs. Source-lowered item order is retained, including nested suite paths
/// already flattened into metadata. No test functions yields an empty vector.
///
/// # Panics
///
/// Panics if a referenced symbol is outside the supplied interner. A different interner with
/// in-range IDs can silently resolve wrong strings; callers must establish symbol ownership.
#[must_use]
pub fn inventory_cases(hir: &HirModule, interner: &Interner) -> Vec<TestCase> {
    let mut cases = Vec::new();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let Some(test) = func.test.as_ref() else {
            continue;
        };
        cases.push(proba_case_from_metadata(item.def_id, test, interner));
    }
    cases
}

/// Resolve display strings while preserving the source-local definition ID and span.
/// All metadata symbols must belong to the supplied interner.
fn proba_case_from_metadata(
    def_id: DefId,
    test: &HirTestMetadata,
    interner: &Interner,
) -> TestCase {
    TestCase {
        def_id,
        name: interner.resolve(test.name).to_owned(),
        suite_path: test
            .suite_path
            .iter()
            .map(|sym| interner.resolve(*sym).to_owned())
            .collect::<Vec<_>>()
            .join("/"),
        span: test.span,
        modifiers: test
            .modifiers
            .iter()
            .map(|m| resolve_modifier(m, interner))
            .collect(),
    }
}

/// Detach modifier strings from their interner without validating or interpreting their payloads.
fn resolve_modifier(modifier: &HirTestModifier, interner: &Interner) -> ProbaModifierView {
    match modifier {
        HirTestModifier::ExpectedFailure => ProbaModifierView::MustFail,
        HirTestModifier::Skip(reason) => {
            ProbaModifierView::Skip(interner.resolve(*reason).to_owned())
        }
        HirTestModifier::Future(reason) => {
            ProbaModifierView::Defer(interner.resolve(*reason).to_owned())
        }
        HirTestModifier::Only => ProbaModifierView::Only,
        HirTestModifier::Tag(tag) => ProbaModifierView::Tag(interner.resolve(*tag).to_owned()),
        HirTestModifier::Timeout(n) => ProbaModifierView::Timeout(*n),
        HirTestModifier::Measure => ProbaModifierView::Benchmark,
        HirTestModifier::Repeat(n) => ProbaModifierView::Repeat(*n),
        HirTestModifier::Flaky(n) => ProbaModifierView::Flaky(*n),
        HirTestModifier::OnlyIn(env) => {
            ProbaModifierView::OnlyIn(interner.resolve(*env).to_owned())
        }
    }
}

/// Copy test metadata directly from a parsed AST [`Program`] without HIR lowering or semantic analysis.
///
/// Matches [`inventory_cases`] in suite flattening, modifier inheritance, and case ordering:
/// top-level `test` / `describe` statements in source order, with each `describe` emitting its
/// direct tests before recursing into nested `describe` blocks. Because no HIR exists yet, every
/// returned [`TestCase`] carries placeholder `DefId(0)` (unused by listing and selection).
///
/// # Panics
///
/// Panics if a referenced symbol is outside the supplied interner.
#[must_use]
pub fn inventory_parsed_cases(program: &Program, interner: &Interner) -> Vec<TestCase> {
    let mut cases = Vec::new();
    for stmt in &program.statements {
        match &stmt.kind {
            StmtKind::Test(case) => {
                cases.push(proba_case_from_ast(case, &[], &[], interner));
            }
            StmtKind::Describe(suite) => {
                collect_parsed_describe_cases(suite, &[], &[], interner, &mut cases);
            }
            _ => {}
        }
    }
    cases
}

/// Flatten one parsed `describe` suite and its nested suites in the same order as HIR lowering.
fn collect_parsed_describe_cases(
    suite: &DescribeDecl,
    inherited_modifiers: &[ProbaModifierView],
    suite_path: &[String],
    interner: &Interner,
    out: &mut Vec<TestCase>,
) {
    let mut combined_suite_path = suite_path.to_vec();
    combined_suite_path.push(interner.resolve(suite.name).to_owned());

    let mut combined_modifiers = inherited_modifiers.to_vec();
    combined_modifiers.extend(
        suite
            .modifiers
            .iter()
            .map(|modifier| resolve_ast_modifier(modifier, interner)),
    );

    for case in &suite.body.tests {
        out.push(proba_case_from_ast(
            case,
            &combined_modifiers,
            &combined_suite_path,
            interner,
        ));
    }

    for nested in &suite.body.nested {
        collect_parsed_describe_cases(
            nested,
            &combined_modifiers,
            &combined_suite_path,
            interner,
            out,
        );
    }
}

/// Build an owned [`TestCase`] from a parsed AST node and its inherited suite context.
fn proba_case_from_ast(
    case: &AstTestCase,
    inherited_modifiers: &[ProbaModifierView],
    suite_path: &[String],
    interner: &Interner,
) -> TestCase {
    let mut modifiers = inherited_modifiers.to_vec();
    modifiers.extend(
        case.modifiers
            .iter()
            .map(|modifier| resolve_ast_modifier(modifier, interner)),
    );
    TestCase {
        def_id: DefId(0),
        name: interner.resolve(case.name).to_owned(),
        suite_path: suite_path.join("/"),
        span: case.span,
        modifiers,
    }
}

/// Detach AST modifier strings from their interner without validating or lowering.
fn resolve_ast_modifier(modifier: &TestModifier, interner: &Interner) -> ProbaModifierView {
    match modifier {
        TestModifier::ExpectedFailure => ProbaModifierView::MustFail,
        TestModifier::Skip(reason) => ProbaModifierView::Skip(interner.resolve(*reason).to_owned()),
        TestModifier::Future(reason) => {
            ProbaModifierView::Defer(interner.resolve(*reason).to_owned())
        }
        TestModifier::Only => ProbaModifierView::Only,
        TestModifier::Tag(tag) => ProbaModifierView::Tag(interner.resolve(*tag).to_owned()),
        TestModifier::Timeout(n) => ProbaModifierView::Timeout(*n),
        TestModifier::Measure => ProbaModifierView::Benchmark,
        TestModifier::Repeat(n) => ProbaModifierView::Repeat(*n),
        TestModifier::Flaky(n) => ProbaModifierView::Flaky(*n),
        TestModifier::OnlyIn(env) => ProbaModifierView::OnlyIn(interner.resolve(*env).to_owned()),
    }
}

/// Whether any supplied case carries `solum`, regardless of other filters or source skips.
///
/// Empty input returns false. Pass the full intended focus scope: the execution APIs use exactly
/// their supplied case slice, not a package-global inventory.
#[must_use]
pub fn has_solum_cases(cases: &[TestCase]) -> bool {
    cases.iter().any(|case| {
        case.modifiers
            .iter()
            .any(|m| matches!(m, ProbaModifierView::Only))
    })
}

/// Explain the first language-selection mismatch, or return `None` when the case is selected.
///
/// `has_solum` must describe the caller's intended focus scope, normally from [`has_solum_cases`].
/// Checks run in focus, name, suite, then tag order; all specified fields must match exactly.
/// This does not check source skips, environment gates, or the harness filter. A `None` result
/// therefore permits further checks, not necessarily execution.
#[must_use]
pub fn selection_skip_reason(
    case: &TestCase,
    selection: &TestSelection,
    has_solum: bool,
) -> Option<String> {
    if has_solum
        && !case
            .modifiers
            .iter()
            .any(|m| matches!(m, ProbaModifierView::Only))
    {
        return Some("faber: not selected by solum".to_owned());
    }

    if let Some(name) = selection.name.as_deref()
        && case.name != name
    {
        return Some(format!("faber: not selected by name {name}"));
    }

    if let Some(suite) = selection.suite.as_deref()
        && case.suite_path != suite
    {
        return Some(format!("faber: not selected by suite {suite}"));
    }

    if let Some(tag) = selection.tag.as_deref()
        && !case
            .modifiers
            .iter()
            .any(|m| matches!(m, ProbaModifierView::Tag(value) if value == tag))
    {
        return Some(format!("faber: not selected by tag {tag}"));
    }

    None
}

/// Return a skip explanation for the first `omitte` or `futurum` in metadata order.
///
/// The authored reason is included even when empty. `None` means neither modifier is present,
/// not that execution is otherwise permitted. Execution APIs honor these skips even when
/// `include_ignored` is true; that flag only retains language-selection mismatch rows.
#[must_use]
pub fn source_skip_reason(case: &TestCase) -> Option<String> {
    for modifier in &case.modifiers {
        match modifier {
            ProbaModifierView::Skip(reason) => {
                return Some(format!("faber: omitte - {reason}"));
            }
            ProbaModifierView::Defer(reason) => {
                return Some(format!("faber: futurum - {reason}"));
            }
            _ => {}
        }
    }
    None
}

/// Execution decision after language selection and source skips have already been handled.
/// Remaining modifiers are enforced or explicitly rejected rather than silently ignored.
enum ExecutionPlan {
    /// Unsupported or invalid execution request; reported as failed, not blocked.
    Reject {
        /// First planning rejection, which expected-failure handling must not invert.
        reason: String,
    },
    /// Environment gate did not match after all other modifiers were checked.
    Skip {
        /// Requested environment name rendered for reporting.
        reason: String,
    },
    /// Validated scheduling controls for invoking the resolved test function.
    Run {
        /// Per-test timeout in seconds, else the caller default, else no wall-clock deadline.
        timeout_secs: Option<u64>,
        /// Positive total attempt count, defaulting to one.
        repeats: u64,
        /// Whether each attempt must produce an eligible body failure.
        erratur: bool,
    },
}

/// Resolve scheduling in metadata order: invalid values reject immediately; the last valid
/// timeout, repeat count, or environment gate wins. Defer environment matching until the end
/// so a mismatch cannot hide an unsupported benchmark/retry request in the same selected case.
/// The caller's default timeout is accepted unchanged, including zero.
fn execution_plan(
    modifiers: &[ProbaModifierView],
    default_timeout_secs: Option<u64>,
) -> ExecutionPlan {
    let mut timeout_secs = default_timeout_secs;
    let mut repeats = 1_u64;
    let mut erratur = false;
    let mut solum_in = None;
    for modifier in modifiers {
        match modifier {
            ProbaModifierView::MustFail => erratur = true,
            ProbaModifierView::Only if forbid_solum() => {
                return ExecutionPlan::Reject {
                    reason: "faber: solum is forbidden here — a focused case would hide every other case"
                        .to_owned(),
                };
            }
            ProbaModifierView::Skip(_)
            | ProbaModifierView::Defer(_)
            | ProbaModifierView::Only
            | ProbaModifierView::Tag(_) => {}
            ProbaModifierView::Timeout(n) => match u64::try_from(*n) {
                Ok(secs) if secs > 0 => timeout_secs = Some(secs),
                _ => {
                    return ExecutionPlan::Reject {
                        reason: format!(
                            "faber: temporis requires a positive wall-clock timeout in seconds, got {n}"
                        ),
                    };
                }
            },
            ProbaModifierView::Repeat(n) => match u64::try_from(*n) {
                Ok(count) if count > 0 => repeats = count,
                _ => {
                    return ExecutionPlan::Reject {
                        reason: format!("faber: repete requires a positive count, got {n}"),
                    };
                }
            },
            ProbaModifierView::Flaky(_) => {
                return ExecutionPlan::Reject {
                    reason: "faber: fragilis is rejected — flaky retries are not executed"
                        .to_owned(),
                };
            }
            ProbaModifierView::Benchmark => {
                return ExecutionPlan::Reject {
                    reason: "faber: metior is rejected — benchmarks are not executed by faber test"
                        .to_owned(),
                };
            }
            ProbaModifierView::OnlyIn(env) => solum_in = Some(env.clone()),
        }
    }
    if let Some(env) = solum_in
        && !solum_in_matches(&env)
    {
        return ExecutionPlan::Skip {
            reason: format!("faber: solum_in - only in {env}"),
        };
    }
    ExecutionPlan::Run {
        timeout_secs,
        repeats,
        erratur,
    }
}

/// Optional process-wide alias for `solum_in`, independent of process environment variables.
/// The CLI sets it before execution; mutex poisoning is recovered to retain the stored value.
static SOLUM_IN_ENV: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Whether `solum` (`only`) is forbidden for this process; see [`set_forbid_solum`].
static FORBID_SOLUM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Forbid `solum` (`only`): a marked case is rejected instead of focusing the run, so it can
/// never silently hide the other cases. Callers that forbid it must also stop applying focus
/// (see [`forbid_solum`]); set it before a run, as with [`set_solum_in_environment`].
pub fn set_forbid_solum(forbid: bool) {
    FORBID_SOLUM.store(forbid, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_forbid_solum`] is on for this process.
#[must_use]
pub fn forbid_solum() -> bool {
    FORBID_SOLUM.load(std::sync::atomic::Ordering::Relaxed)
}

/// Replace the process-wide environment alias accepted by `solum_in`, in addition to the OS name.
///
/// Stores an owned, case-sensitive string without reading or changing environment variables.
/// An empty name is a real alias, not a reset; this API cannot restore the initial `None` state.
/// Set it before a run for stable selection: concurrent calls are mutex-protected but later
/// cases can observe a new value. A poisoned mutex is recovered rather than propagated as a panic.
pub fn set_solum_in_environment(name: &str) {
    let mut configured = SOLUM_IN_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *configured = Some(name.to_owned());
}

/// Match either the configured alias or Rust's OS name, without process-environment access.
/// Take a snapshot rather than holding the global mutex across case planning or execution.
fn solum_in_matches(requested: &str) -> bool {
    let configured = SOLUM_IN_ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    solum_in_matches_in(requested, configured.as_deref(), std::env::consts::OS)
}

/// Pure matching seam: an alias augments, rather than replaces, the always-accepted OS name.
fn solum_in_matches_in(requested: &str, configured: Option<&str>, os: &str) -> bool {
    requested == os || configured == Some(requested)
}

/// Match a harness filter against the display path (`suite/name`) or bare case name.
///
/// `None` accepts every case and ignores `exact`. With `exact`, either string must equal the
/// filter; otherwise a case-sensitive substring suffices. An empty substring accepts every case;
/// an empty exact filter matches only an empty path or name. Suite names are not escaped and
/// source-unit paths are not included. Execution APIs omit mismatches even with `include_ignored`.
#[must_use]
pub fn is_harness_filter_match(case: &TestCase, filter: Option<&str>, exact: bool) -> bool {
    let Some(filter) = filter else {
        return true;
    };
    let path = join_suite_path(&case.suite_path, &case.name);
    if exact {
        path == filter || case.name == filter
    } else {
        path.contains(filter) || case.name.contains(filter)
    }
}
/// What one attempt of a case body did, before expected-failure handling.
///
/// The executor classifies by how the body ended, never by parsing its output. A body that was not
/// run at all is `Refused`: the report calls that blocked, which is neither a pass nor a failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttemptVerdict {
    /// The body returned normally.
    Completed,
    /// The body aborted or trapped; carries the failure message (assertion text, trap line).
    Failed(String),
    /// The body exceeded its wall-clock deadline and was stopped.
    TimedOut,
    /// The body could not be run: the backend declined its shape, its function was missing, or the
    /// attempt could not be set up. Carries the named reason.
    Refused(String),
}

/// One attempt's verdict with the console output the body produced before it ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attempt {
    /// How the body ended.
    pub verdict: AttemptVerdict,
    /// Captured stdout entries, one per line; empty when the body printed nothing.
    pub stdout: Vec<String>,
    /// Captured stderr entries, one per line, without the failure line carried by the verdict.
    pub stderr: Vec<String>,
}

impl Attempt {
    /// An attempt that produced no output, such as a refusal before anything ran.
    #[must_use]
    pub fn without_output(verdict: AttemptVerdict) -> Self {
        Self {
            verdict,
            stdout: Vec::new(),
            stderr: Vec::new(),
        }
    }
}

/// The product layer's way of running one argumentless case body.
///
/// Each call is an independent attempt: the executor owns isolation between attempts, the
/// deadline, and output capture. An executor must not report a body it did not run as completed.
pub trait CaseExecutor {
    /// Run `case`'s body once, stopping it when `timeout` elapses.
    fn run_attempt(&mut self, case: &TestCase, timeout: Option<Duration>) -> Attempt;
}

/// Selection and planning inputs shared by every case in one run.
#[derive(Debug, Clone, Copy)]
pub struct CaseRunOptions<'a> {
    /// Language-level name/suite/tag constraints; mismatches are omitted unless `include_ignored`.
    pub selection: &'a TestSelection,
    /// Harness filter matched against the display path or bare name; see
    /// [`is_harness_filter_match`]. Mismatches are always omitted.
    pub harness_filter: Option<&'a str>,
    /// Require whole-path matches for `harness_filter`.
    pub exact: bool,
    /// Keep language-selection mismatches as skipped rows instead of omitting them. Source skips
    /// are skipped either way and never run.
    pub include_ignored: bool,
    /// Per-attempt wall-clock timeout for cases without a `temporis` modifier; `None` for none.
    pub default_timeout_secs: Option<u64>,
}

/// Pre-execution plan for one proba case after selection and modifier checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannedCase {
    /// Case is omitted from execution and emitted directly as skipped.
    Skipped(CaseResult),
    /// Case failed modifier validation before any attempt ran.
    Failed(CaseResult),
    /// Case should execute `repeats` attempts under the resolved timeout and expected-failure flag.
    Run {
        /// Per-attempt wall-clock deadline, if any.
        timeout: Option<Duration>,
        /// Number of sequential attempts required (`>= 1`).
        repeats: u64,
        /// Strict expected-failure modifier (`expect_failure`).
        expect_failure: bool,
    },
}

/// Evaluate selection, source skips, and modifiers for one case without running it.
///
/// Returns `None` when the case is filtered out by `harness_filter` or omitted as an
/// unshown selection skip (`!options.include_ignored`).
#[must_use]
pub fn plan_case(
    unit_path: &Path,
    case: &TestCase,
    options: &CaseRunOptions<'_>,
    has_focused: bool,
) -> Option<PlannedCase> {
    if !is_harness_filter_match(case, options.harness_filter, options.exact) {
        return None;
    }

    if let Some(reason) = selection_skip_reason(case, options.selection, has_focused) {
        // Selection skips are omitted from the report (not counted as skipped)
        // unless include_ignored is set — matching language-level selection,
        // not Cargo's “ignored suite”.
        return options
            .include_ignored
            .then(|| PlannedCase::Skipped(skipped_result(unit_path, case, reason)));
    }

    if let Some(reason) = source_skip_reason(case) {
        return Some(PlannedCase::Skipped(skipped_result(
            unit_path, case, reason,
        )));
    }

    Some(
        match execution_plan(&case.modifiers, options.default_timeout_secs) {
            ExecutionPlan::Reject { reason } => PlannedCase::Failed(CaseResult {
                unit_path: unit_path.to_path_buf(),
                name: case.name.clone(),
                suite_path: case.suite_path.clone(),
                outcome: CaseOutcome::Failed { message: reason },
                stdout: Vec::new(),
                stderr: Vec::new(),
            }),
            ExecutionPlan::Skip { reason } => {
                PlannedCase::Skipped(skipped_result(unit_path, case, reason))
            }
            ExecutionPlan::Run {
                timeout_secs,
                repeats,
                erratur: expect_failure,
            } => PlannedCase::Run {
                timeout: timeout_secs.map(Duration::from_secs),
                repeats,
                expect_failure,
            },
        },
    )
}

/// Turn a single completed attempt into a [`CaseResult`], applying expected-failure handling.
#[must_use]
pub fn finish_attempt(
    unit_path: &Path,
    case: &TestCase,
    attempt: Attempt,
    expect_failure: bool,
) -> CaseResult {
    let execution = execution_from_attempt(attempt, expect_failure);
    CaseResult {
        unit_path: unit_path.to_path_buf(),
        name: case.name.clone(),
        suite_path: case.suite_path.clone(),
        outcome: execution.outcome,
        stdout: execution.stdout,
        stderr: execution.stderr,
    }
}

/// Select, plan, and run `cases` in order through `executor`, producing one row per reported case.
///
/// Focus (`solum`) is computed over this whole slice before the harness filter. Selection skips
/// precede source skips, which precede execution planning (invalid modifiers fail, environment
/// gates skip). Every remaining case runs `repete` attempts, stopping at the first non-pass.
/// Rows carry `unit_path` as supplied. Empty input, or filtering away every case, returns an empty
/// report. See [`ProbaReport::success`] rather than assuming a report implies success.
#[must_use]
pub fn run_proba_cases(
    unit_path: &Path,
    cases: &[TestCase],
    options: &CaseRunOptions<'_>,
    executor: &mut dyn CaseExecutor,
) -> ProbaReport {
    let has_focused = has_solum_cases(cases);
    let mut results = Vec::with_capacity(cases.len());

    for case in cases {
        let Some(planned) = plan_case(unit_path, case, options, has_focused) else {
            continue;
        };
        let result = match planned {
            PlannedCase::Skipped(row) | PlannedCase::Failed(row) => row,
            PlannedCase::Run {
                timeout,
                repeats,
                expect_failure,
            } => {
                let execution = execute_repeated(repeats, || {
                    // Apply expected-failure handling inside each execution so a passing
                    // expected-error run does not trip the repeat loop's non-Passed short-circuit.
                    let attempt = executor.run_attempt(case, timeout);
                    execution_from_attempt(attempt, expect_failure)
                });
                CaseResult {
                    unit_path: unit_path.to_path_buf(),
                    name: case.name.clone(),
                    suite_path: case.suite_path.clone(),
                    outcome: execution.outcome,
                    stdout: execution.stdout,
                    stderr: execution.stderr,
                }
            }
        };
        results.push(result);
    }

    ProbaReport { results }
}

/// Retain only the last attempt, stopping on any non-pass rather than retrying failures.
/// A zero count would return an unexecuted pass; the production planner excludes that input.
fn execute_repeated(repeats: u64, mut execute: impl FnMut() -> CaseExecution) -> CaseExecution {
    let mut last = CaseExecution::without_output(CaseOutcome::Passed);
    for _ in 0..repeats {
        last = execute();
        if !matches!(last.outcome, CaseOutcome::Passed) {
            return last;
        }
    }
    last
}

/// Turn one attempt into a row verdict, applying strict expected-failure handling.
///
/// A clean `erratur` body fails; a failed one passes; a timeout or a refusal cannot satisfy it.
fn execution_from_attempt(attempt: Attempt, erratur: bool) -> CaseExecution {
    let outcome = match attempt.verdict {
        // Strict-xfail: an erratur case that completes cleanly is a suite
        // failure, not a silently accepted pass.
        AttemptVerdict::Completed if erratur => CaseOutcome::Failed {
            message: "faber: erratur expected the test body to fail, but it completed cleanly"
                .to_owned(),
        },
        AttemptVerdict::Completed => CaseOutcome::Passed,
        AttemptVerdict::Failed(_) if erratur => CaseOutcome::Passed,
        AttemptVerdict::Failed(message) => CaseOutcome::Failed { message },
        AttemptVerdict::TimedOut => CaseOutcome::Failed {
            message: "faber: test exceeded its wall-clock timeout".to_owned(),
        },
        AttemptVerdict::Refused(reason) => CaseOutcome::Blocked { reason },
    };
    CaseExecution {
        outcome,
        stdout: attempt.stdout,
        stderr: attempt.stderr,
    }
}

/// Build one human-readable CLI summary, without printing or appending a newline.
///
/// Verdict precedence is `FAILED`, then `BLOCKED`, otherwise `ok`; counts include reported rows
/// only, not repetitions or filtered-out cases. Empty and all-skipped reports both render `ok`,
/// even though an empty report fails [`ProbaReport::success`]. This text is not an exit-status API.
#[must_use]
pub fn format_summary(report: &ProbaReport) -> String {
    let verdict = if report.failed() > 0 {
        "FAILED"
    } else if report.blocked() > 0 {
        "BLOCKED"
    } else {
        "ok"
    };
    format!(
        "test result: {verdict}. {} passed; {} failed; {} blocked; {} skipped",
        report.passed(),
        report.failed(),
        report.blocked(),
        report.skipped()
    )
}
