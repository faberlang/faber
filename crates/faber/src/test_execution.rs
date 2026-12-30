//! Shared case execution, worker scaling, and package test-unit orchestration for `faber test`.
//!
//! Both the host-only command module (`commands::test`) and the device-runtime adapter
//! (`device_cli::test_cmd`) delegate CPU worker scaling, pre-fork shared JIT session lifecycle,
//! serial/parallel case scheduling, and scoped package test-unit execution here. Backend adapters
//! supply an explicit [`UnitJitSession`] factory and own CPU device setup, host-only forwarding,
//! and manifest worker resolution.

use crate::package::{ForkAttemptSpec, JitCaseExecutor, run_attempts_parallel};
use crate::test_report::{RunMetadata, record_case_results, result_is_failure};
use crate::test_selection::{TestRunOptions, case_matches_options, focused_cases};
use proba::{
    Attempt, AttemptVerdict, CaseOutcome, CaseResult, CaseRunOptions, PlannedCase, ProbaReport,
    TestCase, TestSelection, finish_attempt, has_solum_cases, inventory_cases, plan_case,
    run_proba_cases, source_skip_reason,
};
use radix::module::diagnostics::{Diagnostic, DiagnosticId};
use radix::module::lexer::Interner;
use radix::module::mir::{MirFunctionId, ValidatedMir};
use radix::program::analyze::AnalyzedProgram;
use radix::program::mir::{TestFunctionIds, TestPackageScope};
use std::convert::Infallible;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::Instant;

/// Backend-supplied pre-fork JIT session for executing one unit's cases.
///
/// Adapters implement this trait over their respective `UnitJitPlan` and `CaseDeviceSession`
/// types so scheduling and memory release stay shared without introducing parallel public APIs.
pub(crate) trait UnitJitSession {
    /// Execute `function` inside a forked child process. Never returns.
    fn run_case(&self, function: MirFunctionId) -> Infallible;

    /// Release all executable JIT memory mappings owned by this session.
    ///
    /// # Safety
    ///
    /// Call only after every forked child launched with this session has exited and been reaped.
    unsafe fn free_memory(self);
}

/// Why one test unit could not run: it could not be scoped out of the package analysis, or the
/// MIR link/lowering of its closure failed.
pub(crate) enum UnitFailure {
    /// The requested unit was missing from the graph or its scoped local import closure.
    Setup(Vec<Diagnostic>),
    /// Linking, lowering, or validation of the scoped test package returned diagnostics.
    Link(Vec<Diagnostic>),
}

/// Selected cases for one scoped package test unit, handed to the backend linker callback so it
/// can supply validated MIR, remapped function identities, and an explicit [`UnitJitSession`]
/// factory.
pub(crate) struct ScopedUnitCases<'a> {
    unit_path: &'a Path,
    cases: &'a [TestCase],
    options: &'a TestRunOptions,
    include_ignored: bool,
    metadata: &'a mut RunMetadata,
}

/// Prepared runnable case list for one scoped test unit; construct a backend [`UnitJitSession`]
/// from [`Self::planned_runs`] and execute via [`Self::run`].
pub(crate) struct UnitPlanRunner<'a> {
    unit_path: &'a Path,
    cases: &'a [TestCase],
    options: &'a TestRunOptions,
    include_ignored: bool,
    function_ids: &'a TestFunctionIds,
    planned_runs: Vec<(MirFunctionId, usize)>,
    metadata: &'a mut RunMetadata,
}

impl UnitPlanRunner<'_> {
    /// Planned `(function, attempts)` pairs for runnable cases in this unit.
    #[must_use]
    pub(crate) fn planned_runs(&self) -> &[(MirFunctionId, usize)] {
        &self.planned_runs
    }

    /// Execute all selected cases with `session`, releasing its JIT mappings only after every
    /// forked child has been reaped.
    pub(crate) fn run<S: UnitJitSession>(self, session: S) -> ProbaReport {
        let unit_path = self.unit_path;
        let report = execute_unit_cases(
            unit_path,
            self.cases,
            self.options,
            self.include_ignored,
            |case| {
                self.function_ids
                    .get(&(unit_path.to_path_buf(), case.def_id))
                    .copied()
            },
            |function| session.run_case(function),
            self.metadata,
        );
        // SAFETY: `execute_unit_cases` waits for and reaps every forked child before returning, so
        // no process or entry pointer can invoke code inside `session` after this point.
        unsafe { session.free_memory() };
        report
    }
}

impl ScopedUnitCases<'_> {
    /// Execute this unit's selected cases against a linked MIR program and explicit backend
    /// session callback.
    pub(crate) fn run_with_session<B>(
        self,
        validated: &ValidatedMir<'_>,
        function_ids: &TestFunctionIds,
        run_backend: B,
    ) -> ProbaReport
    where
        B: FnOnce(&Interner, UnitPlanRunner<'_>) -> ProbaReport,
    {
        let Some(interner) = validated.validation().interner.as_interner() else {
            return blocked_unit_report_with_options(
                self.unit_path,
                self.cases,
                self.options,
                false,
                "test lowering produced no interner context",
            );
        };
        let unit_path = self.unit_path;
        // The linker's map names each case's merged function; a case it did not map is blocked.
        let planned_runs = planned_case_attempts(
            unit_path,
            self.cases,
            self.options,
            self.include_ignored,
            |case| {
                function_ids
                    .get(&(unit_path.to_path_buf(), case.def_id))
                    .copied()
            },
        );
        run_backend(
            interner,
            UnitPlanRunner {
                unit_path,
                cases: self.cases,
                options: self.options,
                include_ignored: self.include_ignored,
                function_ids,
                planned_runs,
                metadata: self.metadata,
            },
        )
    }
}

/// Scale per-child CPU device workers when running multiple test processes concurrently, unless
/// the user or package manifest explicitly specified `--threads` / `[device] threads`.
#[must_use]
pub(crate) fn resolve_parallel_cpu_workers(
    explicit_workers: Option<NonZeroU32>,
    jobs: usize,
    available_cpus: usize,
) -> Option<NonZeroU32> {
    if explicit_workers.is_some() || jobs <= 1 {
        return explicit_workers;
    }
    let per_job = (available_cpus / jobs.saturating_mul(2)).max(1);
    let capped = u32::try_from(per_job).unwrap_or(u32::MAX);
    NonZeroU32::new(capped)
}

/// Prepare a shared pre-fork [`UnitJitSession`] for the runnable cases in one unit, execute them
/// (serially or concurrently across `-j` forked children), and release all JIT memory mappings
/// once every child has been reaped.
#[cfg(test)]
pub(crate) fn run_unit_cases_with_shared_jit<F, B, S>(
    unit_path: &Path,
    cases: &[TestCase],
    options: &TestRunOptions,
    include_ignored: bool,
    function_for: F,
    prepare_session: B,
    metadata: &mut RunMetadata,
) -> ProbaReport
where
    F: Fn(&TestCase) -> Option<MirFunctionId>,
    B: FnOnce(&[(MirFunctionId, usize)]) -> S,
    S: UnitJitSession,
{
    let planned_runs =
        planned_case_attempts(unit_path, cases, options, include_ignored, &function_for);
    let session = prepare_session(&planned_runs);
    let report = execute_unit_cases(
        unit_path,
        cases,
        options,
        include_ignored,
        function_for,
        |function| session.run_case(function),
        metadata,
    );
    // SAFETY: `execute_unit_cases` waits for and reaps every forked child before returning, so no
    // process or entry pointer can invoke code inside `session` after this point.
    unsafe { session.free_memory() };
    report
}

fn planned_case_attempts<F>(
    unit_path: &Path,
    cases: &[TestCase],
    options: &TestRunOptions,
    include_ignored: bool,
    function_for: F,
) -> Vec<(MirFunctionId, usize)>
where
    F: Fn(&TestCase) -> Option<MirFunctionId>,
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
    planned_runs
}

/// Execute `cases` for one unit serially (`jobs <= 1`) or across up to `jobs` concurrent forked
/// children while keeping the parent single-threaded and preserving deterministic report order.
pub(crate) fn execute_unit_cases<F, C>(
    unit_path: &Path,
    cases: &[TestCase],
    options: &TestRunOptions,
    include_ignored: bool,
    function_for: F,
    child: C,
    metadata: &mut RunMetadata,
) -> ProbaReport
where
    F: Fn(&TestCase) -> Option<MirFunctionId>,
    C: Fn(MirFunctionId) -> Infallible,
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
        metadata.record_duration(&row, elapsed_ms);
        report.results.push(row);
    }
    report
}

/// Isolate, select, and delegate linking/execution of one test unit of an already-analyzed
/// package.
///
/// The package is analyzed once for the whole run, so local imports still resolve. The MIR linker
/// receives only this unit's local import closure, so an unrelated unit's unsupported lowering
/// cannot fail this run. Frontend errors anywhere in the package must already have been checked by
/// the caller.
///
/// `unit_path` must identify an analyzed node; absence is a [`UnitFailure::Setup`] error. No
/// selected cases returns an empty report without invoking `link_and_run`. Execution appends
/// per-case wall time to `metadata`.
pub(crate) fn run_package_test_unit_with_options<L>(
    analyzed: &AnalyzedProgram,
    unit_path: &Path,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
    metadata: &mut RunMetadata,
    link_and_run: L,
) -> Result<ProbaReport, UnitFailure>
where
    L: FnOnce(
        AnalyzedProgram,
        &TestPackageScope,
        ScopedUnitCases<'_>,
    ) -> Result<ProbaReport, Vec<Diagnostic>>,
{
    let Some((root_id, _)) = analyzed.node_by_path(unit_path) else {
        return Err(UnitFailure::Setup(vec![missing_unit_diagnostic(
            unit_path,
            format!(
                "test unit is not part of the analyzed package: {}",
                unit_path.display()
            ),
        )]));
    };
    let root_id = root_id.clone();
    let package = analyzed.scoped_to_closure(&root_id);

    let Some(unit) = package.nodes.get(&root_id) else {
        return Err(UnitFailure::Setup(vec![missing_unit_diagnostic(
            unit_path,
            format!(
                "test unit was not retained in its local package closure: {}",
                unit_path.display()
            ),
        )]));
    };
    let all_cases = inventory_cases(&unit.analysis.hir, &unit.analysis.interner);
    let available = if focused {
        focused_cases(&all_cases)
    } else {
        all_cases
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
    let scope = TestPackageScope::for_program(&package, functions);

    link_and_run(
        package,
        &scope,
        ScopedUnitCases {
            unit_path,
            cases: &cases,
            options,
            include_ignored,
            metadata,
        },
    )
    .map_err(UnitFailure::Link)
}

/// Represent a unit setup/link failure for the same focused, filtered selection as execution.
///
/// Source-skipped cases remain skipped; all other selected cases become blocked with the unit
/// path appended to the reason. No captured output, meter snapshot, or duration is fabricated,
/// and no case is executed. This fallback does not interpret other execution-time modifiers.
#[must_use]
pub(crate) fn blocked_unit_report_with_options(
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

/// Proba's selection inputs for one already-selected case: selection is owned by `test_selection`,
/// so proba sees an unconstrained selection and decides only modifiers, skips, and verdicts.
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

fn missing_unit_diagnostic(unit_path: &Path, message: String) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(DiagnosticId::TestUnitMissingFromPackage, message)
        .with_file(unit_path.display().to_string())
}
