//! Inventory, selection, and MIR-interpreter execution of Faber `proba` cases.
//!
//! Available with the `runner` feature. HIR test metadata becomes an owned inventory;
//! selected synthetic test functions run through `radix_mir_runner` and produce report rows
//! with captured console output and optional measurements. Parsing and semantic analysis belong
//! to the module/program layers, HIR-to-MIR lowering to `radix_mir_lower`, and MIR validation
//! to `radix_mir`. Package discovery/linking, CLI rendering, and exit status live outside this
//! crate; no code-generation backend or Cargo test harness is involved in case execution.
//!
//! Inventory requires the HIR's matching interner, not necessarily a fully analyzed module.
//! Execution instead requires coherent analyzed state or a `ValidatedMir` token carrying its
//! program and context. Single-module lookup uses original source `DefId`s; linked execution
//! requires the caller's `(module path, original DefId)` to MIR-function map. Inventory and
//! execution borrow compiler data without modifying it and preserve the supplied case order.
//!
//! Frontend and lowering failures return `RunSourceError` before any case runs. Per-case
//! capability gaps and missing identities are blocked; invalid execution modifiers, wall-clock
//! timeouts, and step-budget stops fail closed. Strict expected failures invert ordinary runner
//! failures, not blocked, timeout, or step-budget outcomes. Source skips remain skips even when
//! `include_ignored` is enabled. Repetitions produce one row, retaining only the last attempted
//! execution's output and measurements.
//!
//! Runner output is buffered, not printed or rendered as compiler diagnostics here. Buffering
//! is not a sandbox: native routes and dispatchers may perform filesystem, process, or other
//! external effects, which are not rolled back. Each attempt resets shared runner execution
//! state; runner calls temporarily silence the process panic hook while catching unwinds.
//! The hook mutex coordinates only this crate's hook replacements; callers must coordinate
//! concurrent executions, shared-state users, and other hook changes, and avoid reentry.
//! Step budgets and optional wall-clock deadlines are cooperative runner limits, not a hard
//! bound on blocking host/device work. Source analysis may read imports through the program
//! layer. See `faber`'s test command for product orchestration and `radix_mir_runner::Host`
//! for the execution-effect boundary.

#![cfg(feature = "runner")]

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;

use radix::hir::{DefId, HirItemKind, HirModule, HirTestMetadata, HirTestModifier};
use radix::lexer::Interner;
use radix::mir::{
    BufferHost, KernelLowering, MirFunctionId, MirLoweringOptions, RunSourceError, RunnerError,
    RunnerKernelPolicy, RunnerStats, ValidatedMir, lower_analyzed_unit, reset_execution_state,
    run_function_with_limits_and_kernel_policy,
    run_function_with_stats_and_limits_and_kernel_policy,
};
use radix::module::{AnalyzedModule, Session};
use radix::program::analyze_prepared_program_name;
use radix_mir_runner::kernel_dispatch::ResidencyHook;
use radix_mir_runner::{
    RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED, RUNNER_ISSUE_WALL_CLOCK_TIMEOUT,
    run_function_with_limits_and_kernel_dispatcher,
};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// Only hook replacement and the trapped runner call are serialized. The reset and dispatcher
// opener happen before this lock, so it is not an execution-state isolation mechanism.
static PANIC_HOOK_LOCK: Mutex<()> = Mutex::new(());

/// Kernel-call route shared by every execution attempt in a case batch.
///
/// The route must match how kernels were lowered in the supplied MIR. Choosing a policy does
/// not establish device availability; dispatchers and their resources are supplied by the caller.
#[derive(Clone, Copy)]
pub enum CaseKernels<'a> {
    /// Run without installing a dispatcher, using the supplied runner policy.
    ///
    /// Use `Refuse` to reject compute-stage calls or `Execute` for sequential host-form kernels
    /// (the reference route, not a device launch). A `Dispatch` policy here supplies no hook;
    /// use the other variant when calls must reach a dispatcher.
    Runner(RunnerKernelPolicy),
    /// Open a dispatcher for each attempted execution, including each repetition.
    ///
    /// The returned hook must understand this validated program's function IDs and remain usable
    /// through runner completion. A fresh session is needed when the runner's end-of-program
    /// `finish` tears down the previous one. Kernel calls, and plain calls claimed by the hook,
    /// use the dispatch route. Opening happens even if the body makes no kernel calls.
    ///
    /// An opener error becomes a blocked reason with no captured output or stats, before
    /// expected-failure handling. The opener is outside the unwind catcher and deadline;
    /// its panics propagate and it must not reenter case execution.
    Dispatch(&'a dyn Fn() -> Result<ResidencyHook, String>),
}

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
pub struct ProbaCase {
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
    /// Ordinary runner failures and any caught runner unwind satisfy this marker; missing
    /// functions, dispatcher-open errors, capability gaps, timeouts, and step-budget stops do not.
    Erratur,

    /// Skip without executing, carrying the authored reason (which may be empty).
    Omitte(String),
    /// Defer without executing, carrying the authored reason (which may be empty).
    Futurum(String),
    /// Focus marker: if any case in the supplied batch has it, nonfocused cases are filtered out.
    Solum,
    /// Exact tag value used by selection; empty tags are preserved and multiple tags are allowed.
    Tag(String),
    /// Wall-clock timeout in seconds for each attempt, overriding the caller's default.
    /// Nonpositive values fail execution planning; the last valid value wins if repeated.
    Temporis(i64),
    /// Benchmark request, currently rejected as a failed case before the body runs.
    Metior,
    /// Total number of attempts, not extra retries; execution stops on the first non-pass.
    /// Nonpositive values fail execution planning; the last valid count wins if repeated.
    Repete(i64),
    /// Flaky-retry request with its original count, currently rejected regardless of count.
    Fragilis(i64),
    /// Exact environment or OS name required to run; a mismatch skips the case.
    /// The last value wins if repeated; no process environment variable is consulted.
    SolumIn(String),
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
    /// Execution could not establish a verdict because an identity, dispatcher, or runner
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

/// Report row for one case, with output and optional measurements from its last attempt.
///
/// Repetition does not accumulate output or stats: the first non-pass, or the final successful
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
    /// Panic-hook output is suppressed during runner execution, not captured here.
    pub stderr: Vec<String>,
    /// Interpreter meter snapshot when requested and returned by the runner, including on
    /// recorded runtime failures. `None` also covers setup failures and caught unwinds, even
    /// when execution began; skipped, rejected, and output-free constructed rows have none.
    pub stats: Option<RunnerStats>,
}

/// One attempt's captured data, before the caller attaches source and display identity.
#[derive(Debug)]
struct CaseExecution {
    outcome: CaseOutcome,
    stdout: Vec<String>,
    stderr: Vec<String>,
    stats: Option<RunnerStats>,
}

impl CaseExecution {
    /// Preserve a planning/setup verdict without suggesting that a runner meter was produced.
    fn without_output(outcome: CaseOutcome) -> Self {
        Self {
            outcome,
            stdout: Vec::new(),
            stderr: Vec::new(),
            stats: None,
        }
    }
}

impl CaseResult {
    /// Construct a row from caller-owned identity and verdict, without running anything.
    ///
    /// Output vectors are empty and stats are `None`. Paths and names are stored verbatim;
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
            stats: None,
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

/// Attach inventory identity to a skip without opening a dispatcher or creating a runner host.
fn skipped_result(unit_path: &Path, case: &ProbaCase, reason: String) -> CaseResult {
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
/// or MIR lowering occurs. Source-lowered item order is retained, including nested suite paths
/// already flattened into metadata. No test functions yields an empty vector.
///
/// # Panics
///
/// Panics if a referenced symbol is outside the supplied interner. A different interner with
/// in-range IDs can silently resolve wrong strings; callers must establish symbol ownership.
#[must_use]
pub fn inventory_cases(hir: &HirModule, interner: &Interner) -> Vec<ProbaCase> {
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
) -> ProbaCase {
    ProbaCase {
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
        HirTestModifier::Erratur => ProbaModifierView::Erratur,
        HirTestModifier::Omitte(reason) => {
            ProbaModifierView::Omitte(interner.resolve(*reason).to_owned())
        }
        HirTestModifier::Futurum(reason) => {
            ProbaModifierView::Futurum(interner.resolve(*reason).to_owned())
        }
        HirTestModifier::Solum => ProbaModifierView::Solum,
        HirTestModifier::Tag(tag) => ProbaModifierView::Tag(interner.resolve(*tag).to_owned()),
        HirTestModifier::Temporis(n) => ProbaModifierView::Temporis(*n),
        HirTestModifier::Metior => ProbaModifierView::Metior,
        HirTestModifier::Repete(n) => ProbaModifierView::Repete(*n),
        HirTestModifier::Fragilis(n) => ProbaModifierView::Fragilis(*n),
        HirTestModifier::SolumIn(env) => {
            ProbaModifierView::SolumIn(interner.resolve(*env).to_owned())
        }
    }
}

/// Whether any supplied case carries `solum`, regardless of other filters or source skips.
///
/// Empty input returns false. Pass the full intended focus scope: the execution APIs use exactly
/// their supplied case slice, not a package-global inventory.
#[must_use]
pub fn has_solum_cases(cases: &[ProbaCase]) -> bool {
    cases.iter().any(|case| {
        case.modifiers
            .iter()
            .any(|m| matches!(m, ProbaModifierView::Solum))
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
    case: &ProbaCase,
    selection: &TestSelection,
    has_solum: bool,
) -> Option<String> {
    if has_solum
        && !case
            .modifiers
            .iter()
            .any(|m| matches!(m, ProbaModifierView::Solum))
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
pub fn source_skip_reason(case: &ProbaCase) -> Option<String> {
    for modifier in &case.modifiers {
        match modifier {
            ProbaModifierView::Omitte(reason) => {
                return Some(format!("faber: omitte - {reason}"));
            }
            ProbaModifierView::Futurum(reason) => {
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
        /// A deadline outside `Instant`'s range is later treated as absent; the step guard remains.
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
            ProbaModifierView::Erratur => erratur = true,
            ProbaModifierView::Solum if forbid_solum() => {
                return ExecutionPlan::Reject {
                    reason: "faber: solum is forbidden here — a focused case would hide every other case"
                        .to_owned(),
                };
            }
            ProbaModifierView::Omitte(_)
            | ProbaModifierView::Futurum(_)
            | ProbaModifierView::Solum
            | ProbaModifierView::Tag(_) => {}
            ProbaModifierView::Temporis(n) => match u64::try_from(*n) {
                Ok(secs) if secs > 0 => timeout_secs = Some(secs),
                _ => {
                    return ExecutionPlan::Reject {
                        reason: format!(
                            "faber: temporis requires a positive wall-clock timeout in seconds, got {n}"
                        ),
                    };
                }
            },
            ProbaModifierView::Repete(n) => match u64::try_from(*n) {
                Ok(count) if count > 0 => repeats = count,
                _ => {
                    return ExecutionPlan::Reject {
                        reason: format!("faber: repete requires a positive count, got {n}"),
                    };
                }
            },
            ProbaModifierView::Fragilis(_) => {
                return ExecutionPlan::Reject {
                    reason: "faber: fragilis is rejected — flaky retries are not executed"
                        .to_owned(),
                };
            }
            ProbaModifierView::Metior => {
                return ExecutionPlan::Reject {
                    reason: "faber: metior is rejected — benchmarks are not executed by faber test"
                        .to_owned(),
                };
            }
            ProbaModifierView::SolumIn(env) => solum_in = Some(env.clone()),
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
pub fn is_harness_filter_match(case: &ProbaCase, filter: Option<&str>, exact: bool) -> bool {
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

/// Analyze supplied Faber source, lower the whole unit, and report its selected test cases.
///
/// `session` supplies reader/analysis configuration. `name` is both the diagnostic name and
/// the report's source-unit path label; it need not name an existing file. When it does, program
/// preparation discovers import contracts and may read dependencies from disk. The source text
/// itself comes from `source`. Lowering occurs before selection, even for an empty inventory.
///
/// Host-form kernel lowering uses sequential `Execute`; device-form lowering uses `Refuse`.
/// This route never opens a device dispatcher. Filtering, repeats, timeouts, stats, and execution
/// effects follow [`run_proba_on_validated`]; in particular, `Ok` does not mean all cases passed.
///
/// # Errors
///
/// Returns `RunSourceError::Frontend` for preparation or semantic-analysis diagnostics, or
/// `RunSourceError::Mir` for whole-unit lowering/validation errors. No case runs on either error.
/// Runner errors are represented in report verdicts, not `RunSourceError::Stepper`.
pub fn run_proba_source(
    session: &Session,
    name: &str,
    source: &str,
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    collect_stats: bool,
) -> Result<ProbaReport, RunSourceError> {
    let mut analysis =
        analyze_prepared_program_name(session, name, source).map_err(RunSourceError::Frontend)?;
    // The session's kernel lowering names the route: host-form kernels are the
    // CPU oracle route and run under `Execute`; device-form kernels stay
    // refused by the runner.
    let kernel_lowering = session.config.kernel_lowering;
    let kernel_policy = match kernel_lowering {
        KernelLowering::Host => RunnerKernelPolicy::Execute,
        KernelLowering::Device => RunnerKernelPolicy::Refuse,
    };
    run_proba_on_analyzed_with_unit_path(
        &mut analysis,
        Path::new(name),
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        collect_stats,
        kernel_lowering,
        kernel_policy,
    )
}

/// Lower an already-analyzed module in device form and run its selected cases, refusing kernels.
///
/// `unit` must carry coherent HIR, interner, type arena, and analysis side tables from the same
/// analysis. Despite the mutable parameter, this route only borrows the module's application view
/// and does not change it. The entire unit is lowered before case filtering. Result rows have an
/// empty source-unit path because no path is supplied; suite/name identity is retained.
///
/// Filtering and execution controls follow [`run_proba_on_validated`]. Use [`run_proba_source`]
/// when lowering should follow a session's kernel configuration instead of this fixed route.
///
/// # Errors
///
/// Returns `RunSourceError::Mir` for lowering or validation failure, before any case runs.
/// Per-case runner setup and runtime errors become report verdicts rather than outer errors.
pub fn run_proba_on_analyzed(
    unit: &mut AnalyzedModule,
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    collect_stats: bool,
) -> Result<ProbaReport, RunSourceError> {
    run_proba_on_analyzed_with_unit_path(
        unit,
        Path::new(""),
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        collect_stats,
        KernelLowering::Device,
        RunnerKernelPolicy::Refuse,
    )
}

/// Preserve inventory IDs before lowering, then keep the validated token and its context alive
/// for the whole run. Lower before filtering so selection cannot mask a whole-unit lowering error.
#[allow(clippy::too_many_arguments)]
fn run_proba_on_analyzed_with_unit_path(
    unit: &mut AnalyzedModule,
    unit_path: &Path,
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    collect_stats: bool,
    kernel_lowering: KernelLowering,
    kernel_policy: RunnerKernelPolicy,
) -> Result<ProbaReport, RunSourceError> {
    let cases = inventory_cases(&unit.hir, &unit.interner);
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions {
            kernel_lowering,
            ..Default::default()
        },
    )
    .map_err(RunSourceError::Mir)?;
    Ok(run_proba_on_validated_with_unit_path(
        &lowered.validated,
        unit_path,
        &cases,
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        collect_stats,
        kernel_policy,
    ))
}

/// Execute cases against validated single-module MIR with original source definition IDs.
///
/// `cases` must originate from the module represented by `validated`, whose validation context
/// must include the matching interner and type information. Each case must identify an
/// argumentless test body; normal return values are discarded. Each `def_id` is resolved by finding
/// a MIR function whose `source` is that original ID, not by casting it to a MIR ID. Missing
/// functions yield blocked rows. For linked programs with rewritten IDs, use
/// [`run_proba_on_validated_with_function_ids`] instead. No lowering or revalidation occurs here.
///
/// # Selection and results
///
/// Cases are processed in slice order, without sorting or deduplication. Focus (`solum`) is
/// computed over this whole slice, before the harness filter. `harness_filter` and `exact` follow
/// [`is_harness_filter_match`]; mismatches are omitted. Then [`TestSelection`] and focus apply.
/// `include_ignored` retains those mismatches as skipped rows instead of omitting them; it never
/// forces source-skipped cases to run. Source skips precede execution-plan checks, then environment
/// gates apply. Empty input, or filtering away every case, returns an empty report.
///
/// Each remaining case produces one row with an empty source-unit path. Invalid execution
/// modifiers fail; missing functions and runner capability gaps block. Runner errors and caught
/// runner unwinds become verdicts, not a returned `Result`. Strict `erratur` handling accepts
/// ordinary runner failures or caught runner unwinds, but not timeout/step-budget stops or
/// blocking. Other errors, including setup/internal errors outside those classifications, remain
/// eligible expected failures. See [`ProbaReport::success`] rather than assuming a report implies
/// success.
///
/// # Execution controls and effects
///
/// `default_timeout_secs` is the per-attempt wall-clock timeout unless a valid `temporis`
/// overrides it. `None` supplies no deadline; `Some(0)` is accepted as an immediate deadline.
/// An unrepresentable deadline is treated as absent. The runner's default test step budget
/// applies in all cases; limits are cooperative and do not cancel blocking host work.
/// `kernel_policy` installs no dispatcher: use `Refuse` or host-form `Execute` here.
///
/// `repete` stops at the first non-pass and retains only the last attempted execution's output
/// and stats. Every runner invocation uses a fresh [`BufferHost`] after shared execution state is
/// reset. `collect_stats` requests the interpreter meter, but setup errors and caught unwinds leave
/// stats absent. Runtime errors returned normally can retain stats. Console output is buffered,
/// while native-route effects are not sandboxed or rolled back. A temporary process panic hook
/// suppresses runner unwind output and is restored afterward. Callers must coordinate concurrent
/// shared-state executions and hook changes, and must not reenter execution from runner callbacks.
#[must_use]
pub fn run_proba_on_validated(
    validated: &ValidatedMir<'_>,
    cases: &[ProbaCase],
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    collect_stats: bool,
    kernel_policy: RunnerKernelPolicy,
) -> ProbaReport {
    run_proba_on_validated_with_unit_path(
        validated,
        Path::new(""),
        cases,
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        collect_stats,
        kernel_policy,
    )
}

/// Adapt original source-ID lookup to the shared case loop while retaining a report path label.
fn run_proba_on_validated_with_unit_path(
    validated: &ValidatedMir<'_>,
    unit_path: &Path,
    cases: &[ProbaCase],
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    collect_stats: bool,
    kernel_policy: RunnerKernelPolicy,
) -> ProbaReport {
    run_proba_cases(
        validated,
        unit_path,
        cases,
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        collect_stats,
        CaseKernels::Runner(kernel_policy),
        |case| mir_function_id_from_def(validated, case.def_id),
    )
}

/// Execute one source module's cases against a linked, validated MIR program.
///
/// `cases` retain their original module-local HIR IDs. Supply the linker's `function_ids` map
/// for this exact program, keyed by `(module_path, original DefId)`. Paths are used as supplied,
/// without canonicalization; the same path must identify both inventory and map entries. Each
/// mapped MIR ID must name the corresponding argumentless test function in `validated`.
/// Missing map entries block rather than falling back to source-ID or name lookup. An invalid
/// mapped MIR ID reaches runner setup and is reported according to its runner error identity.
///
/// Report rows use `module_path`; focus is scoped only to the supplied case slice, not every
/// module in the linked program. Filtering, timeouts, repetitions, capture, and shared-state
/// coordination follow [`run_proba_on_validated`]. `kernels` chooses either a runner policy or
/// a per-attempt dispatcher opener; the dispatcher must belong to this linked program.
/// Opener errors block before body/expected-failure handling. Every case is processed despite
/// earlier failures; no package linking, discovery, or fail-fast policy is performed here.
///
/// # Panics
///
/// A panic from a `CaseKernels::Dispatch` opener propagates: opening occurs outside the runner's
/// unwind catcher. Runner unwinds are caught and classified as described above.
#[must_use]
pub fn run_proba_on_validated_with_function_ids(
    validated: &ValidatedMir<'_>,
    module_path: &Path,
    cases: &[ProbaCase],
    function_ids: &HashMap<(PathBuf, DefId), MirFunctionId>,
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    collect_stats: bool,
    kernels: CaseKernels<'_>,
) -> ProbaReport {
    let module_path = module_path.to_path_buf();
    run_proba_cases(
        validated,
        &module_path,
        cases,
        selection,
        harness_filter,
        exact,
        include_ignored,
        default_timeout_secs,
        collect_stats,
        kernels,
        |case| {
            function_ids
                .get(&(module_path.clone(), case.def_id))
                .copied()
        },
    )
}

/// Shared selection-to-report boundary; identity lookup is injected so linked IDs are never
/// guessed from module-local IDs. Selection/source skips precede planning and function lookup,
/// allowing intentionally skipped or unsupported-plan cases to report without executable MIR.
fn run_proba_cases(
    validated: &ValidatedMir<'_>,
    unit_path: &Path,
    cases: &[ProbaCase],
    selection: &TestSelection,
    harness_filter: Option<&str>,
    exact: bool,
    include_ignored: bool,
    default_timeout_secs: Option<u64>,
    collect_stats: bool,
    kernels: CaseKernels<'_>,
    function_id_for_case: impl Fn(&ProbaCase) -> Option<MirFunctionId>,
) -> ProbaReport {
    let has_solum = has_solum_cases(cases);
    let mut results = Vec::with_capacity(cases.len());

    for case in cases {
        if !is_harness_filter_match(case, harness_filter, exact) {
            continue;
        }

        if let Some(reason) = selection_skip_reason(case, selection, has_solum) {
            // Selection skips are omitted from the report (not counted as skipped)
            // unless include_ignored is set — matching language-level selection,
            // not Cargo's “ignored suite”.
            if include_ignored {
                results.push(skipped_result(unit_path, case, reason));
            }
            continue;
        }

        if let Some(reason) = source_skip_reason(case) {
            results.push(skipped_result(unit_path, case, reason));
            continue;
        }

        let execution = match execution_plan(&case.modifiers, default_timeout_secs) {
            ExecutionPlan::Reject { reason } => {
                CaseExecution::without_output(CaseOutcome::Failed { message: reason })
            }
            ExecutionPlan::Skip { reason } => {
                CaseExecution::without_output(CaseOutcome::Skipped { reason })
            }
            ExecutionPlan::Run {
                timeout_secs,
                repeats,
                erratur,
            } => match function_id_for_case(case) {
                Some(function_id) => execute_case_repeated(
                    validated,
                    function_id,
                    timeout_secs,
                    repeats,
                    erratur,
                    collect_stats,
                    kernels,
                ),
                None => CaseExecution::without_output(CaseOutcome::Blocked {
                    reason: format!(
                        "proba case {:?} has no lowered MIR function (def #{})",
                        case.name, case.def_id.0
                    ),
                }),
            },
        };
        results.push(CaseResult {
            unit_path: unit_path.to_path_buf(),
            name: case.name.clone(),
            suite_path: case.suite_path.clone(),
            outcome: execution.outcome,
            stdout: execution.stdout,
            stderr: execution.stderr,
            stats: execution.stats,
        });
    }

    ProbaReport { results }
}

/// Find the first MIR function retaining this original source ID; `None` blocks the case.
/// Only valid before package source identities have been rewritten; no numeric-ID cast is safe.
fn mir_function_id_from_def(validated: &ValidatedMir<'_>, def_id: DefId) -> Option<MirFunctionId> {
    validated
        .program()
        .functions
        .iter()
        .find(|function| function.source == Some(def_id))
        .map(|function| function.id)
}

/// Give each repetition independent runner state, host capture, limits, and expected-failure
/// handling. Execution planning guarantees a positive repeat count before entering this wrapper.
fn execute_case_repeated(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    timeout_secs: Option<u64>,
    repeats: u64,
    erratur: bool,
    collect_stats: bool,
    kernels: CaseKernels<'_>,
) -> CaseExecution {
    execute_repeated(repeats, || {
        // Apply erratur inside each execution so a passing expected-error run
        // does not trip the repeat loop's non-Passed short-circuit.
        execute_case(
            validated,
            function_id,
            timeout_secs,
            erratur,
            collect_stats,
            kernels,
        )
    })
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

/// Run one argumentless test body, converting both runner diagnostics and caught unwinds into
/// report data. The validated context and function ID must describe the same executable program.
/// Reset and dispatcher opening occur before the hook lock/catcher; neither is protected by it.
fn execute_case(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    timeout_secs: Option<u64>,
    erratur: bool,
    collect_stats: bool,
    kernels: CaseKernels<'_>,
) -> CaseExecution {
    // Each attempt is an independent program: reset shared native execution resources, not just
    // entropy. This happens outside the hook lock, so concurrent users must coordinate externally.
    reset_execution_state();
    // A device route opens its dispatcher before the case starts; a device
    // that cannot open blocks the case, naming why.
    let dispatcher = match kernels {
        CaseKernels::Runner(_) => None,
        CaseKernels::Dispatch(open) => match open() {
            Ok(dispatcher) => Some(dispatcher),
            Err(reason) => {
                return CaseExecution::without_output(CaseOutcome::Blocked { reason });
            }
        },
    };
    let kernel_policy = match kernels {
        CaseKernels::Runner(policy) => policy,
        CaseKernels::Dispatch(_) => RunnerKernelPolicy::Dispatch,
    };
    let mut host = BufferHost::default();
    // Wall-clock deadline from the resolved timeout (per-test temporis, else
    // the CLI default). A horizon past `Instant`'s representable range cannot
    // form a deadline; the runner's default step budget still applies as a
    // backstop via the `None` step-budget argument.
    let deadline =
        timeout_secs.and_then(|secs| Instant::now().checked_add(Duration::from_secs(secs)));
    // BufferHost abort/exit unwind instead of terminating the process. The catcher also captures
    // other runner panics; it cannot distinguish an assertion unwind from an internal panic.
    // Silence the global hook so intercepted failures do not print uncaptured backtraces, and
    // restore it before interpreting the result. Only this crate's hook changes share the lock.
    let panic_hook_guard = PANIC_HOOK_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let trapped = catch_unwind(AssertUnwindSafe(|| {
        if let Some(dispatcher) = &dispatcher {
            match run_function_with_limits_and_kernel_dispatcher(
                validated,
                function_id,
                &mut host,
                None,
                deadline,
                collect_stats,
                dispatcher,
            ) {
                Ok(outcome) => (outcome.result, collect_stats.then_some(outcome.stats)),
                Err(errors) => (Err(errors), None),
            }
        } else if collect_stats {
            match run_function_with_stats_and_limits_and_kernel_policy(
                validated,
                function_id,
                &mut host,
                None,
                deadline,
                kernel_policy,
            ) {
                Ok(outcome) => (outcome.result, Some(outcome.stats)),
                Err(errors) => (Err(errors), None),
            }
        } else {
            (
                run_function_with_limits_and_kernel_policy(
                    validated,
                    function_id,
                    &mut host,
                    None,
                    deadline,
                    kernel_policy,
                ),
                None,
            )
        }
    }));
    std::panic::set_hook(previous_hook);
    drop(panic_hook_guard);
    let (run_result, stats) = match trapped {
        Ok(pair) => pair,
        Err(payload) => {
            let outcome = if erratur {
                CaseOutcome::Passed
            } else if let Some(reason) = host.last_abort.clone() {
                CaseOutcome::Failed { message: reason }
            } else {
                let message = abort_message_from_payload(payload.as_ref())
                    .unwrap_or_else(|| "proba case aborted".to_owned());
                CaseOutcome::Failed { message }
            };
            return CaseExecution {
                outcome,
                stdout: captured_stdout(&host),
                stderr: host.stderr_lines,
                stats: None,
            };
        }
    };
    CaseExecution {
        outcome: outcome_from_run_result(run_result, erratur),
        stdout: captured_stdout(&host),
        stderr: host.stderr_lines,
        stats,
    }
}

/// Keep unfinished raw stdout visible even when the body aborts before a line-closing scribe.
/// Entries preserve `BufferHost`'s grouping rather than splitting raw text on embedded newlines.
fn captured_stdout(host: &BufferHost) -> Vec<String> {
    let mut stdout = host.stdout_lines.clone();
    if !host.pending_stdout.is_empty() {
        stdout.push(host.pending_stdout.clone());
    }
    stdout
}

/// Apply strict expected-failure handling after structured runner-error classification.
/// A clean expected-failure body fails; capability gaps and explicit timeout/step-budget issues
/// cannot satisfy it. Classification uses identity, never wording that could change in rendering.
fn outcome_from_run_result(result: Result<(), Vec<RunnerError>>, erratur: bool) -> CaseOutcome {
    match result {
        // Strict-xfail: an erratur case that completes cleanly is a suite
        // failure, not a silently accepted pass.
        Ok(()) if erratur => CaseOutcome::Failed {
            message: "faber: erratur expected the test body to fail, but it completed cleanly"
                .to_owned(),
        },
        Ok(()) => CaseOutcome::Passed,
        Err(errors) => {
            let outcome = case_outcome_from_runner_errors(&errors);
            if erratur && !errors.iter().any(is_execution_limit) {
                match outcome {
                    CaseOutcome::Failed { .. } => CaseOutcome::Passed,
                    other => other,
                }
            } else {
                outcome
            }
        }
    }
}

/// Only these two execution-limit identities are excluded from expected-failure inversion here.
fn is_execution_limit(error: &RunnerError) -> bool {
    error.issue == RUNNER_ISSUE_WALL_CLOCK_TIMEOUT
        || error.issue == RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED
}

/// Classify by timeout, step budget, unsupported code, then ordinary failure, in that order.
/// Multiple diagnostics are joined only for display; an empty list still yields a failed verdict.
fn case_outcome_from_runner_errors(errors: &[RunnerError]) -> CaseOutcome {
    // Verdicts consume runner identity; prose is only report detail. Preserve
    // timeout/budget precedence when an execution reports several errors.
    let message = format_runner_errors(errors);
    if errors
        .iter()
        .any(|error| error.issue == RUNNER_ISSUE_WALL_CLOCK_TIMEOUT)
    {
        CaseOutcome::Failed {
            message: "faber: test exceeded its wall-clock timeout".to_owned(),
        }
    } else if errors
        .iter()
        .any(|error| error.issue == RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED)
    {
        CaseOutcome::Failed {
            message: format!("temporis: {message}"),
        }
    } else if errors
        .iter()
        .any(|error| error.code == "runner_unsupported")
    {
        CaseOutcome::Blocked { reason: message }
    } else {
        CaseOutcome::Failed { message }
    }
}

/// Preserve runner diagnostic order in human-readable detail; empty input produces empty text.
fn format_runner_errors(errors: &[RunnerError]) -> String {
    errors
        .iter()
        .map(|error| error.message.clone())
        .collect::<Vec<_>>()
        .join("; ")
}

/// Recognize Rust's common string panic payloads; opaque payloads use the caller's fallback.
/// A recorded `BufferHost` abort reason takes precedence over this payload-derived detail.
fn abort_message_from_payload(payload: &(dyn std::any::Any + Send)) -> Option<String> {
    if let Some(message) = payload.downcast_ref::<String>() {
        return Some(strip_abort_prefix(message));
    }
    if let Some(message) = payload.downcast_ref::<&str>() {
        return Some(strip_abort_prefix(message));
    }
    None
}

/// Hide the `BufferHost` abort wrapper while leaving exit and unrelated panic messages unchanged.
fn strip_abort_prefix(message: &str) -> String {
    message
        .strip_prefix("runner abort: ")
        .unwrap_or(message)
        .to_owned()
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
