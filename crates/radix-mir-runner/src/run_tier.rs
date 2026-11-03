//! Execute validated MIR to classify the runner's observed completion outcome.
//!
//! `capability.rs` answers the structural dispatch question without running code. This module
//! instead executes the explicit entry with [`run_function_with_limits_and_kernel_policy`], then
//! translates success, runner errors, and unwind payloads into [`Lowerability`]. Execution still
//! requires an interner and an explicit entry function; MIR validation alone does not establish
//! those runner-specific prerequisites.
//!
//! A fresh [`BufferHost`] captures diagnostic scribes and supplies default input and direct process
//! state. A wrapper traps host exit/abort as typed unwind payloads; captured output and normal
//! return values are discarded, not verified. Direct optional host methods not overridden by the
//! wrapper remain unavailable, even where `BufferHost` implements them. The result is an observed
//! [`Lowerability`] verdict, not a rewritten program or a full capability inventory.
//!
//! Limits bound basic-block visits and cooperatively check elapsed time, not time spent inside
//! one operation. Native routes in `routes.rs` bypass the buffer's route overrides and can perform
//! real I/O or launch processes; blocking leaves cannot be interrupted by the interpreter's
//! deadline. Shared native-leaf state is not reset before or after classification. This is not a
//! sandbox, a rollback boundary, or a hard wall-clock limit. Returned verdicts distinguish imposed
//! limits, policy outcomes, and unexpected panics; they prove nothing about unexecuted paths or
//! output equivalence. Structural classification remains in `capability.rs`, and `lib.rs` owns
//! ordinary execution with a caller-supplied host.

use crate::{
    BufferHost, Host, RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED, RUNNER_ISSUE_WALL_CLOCK_TIMEOUT,
    RunnerError, RunnerKernelPolicy, Value, run_function_with_limits_and_kernel_policy,
};
use radix_lexer::Span;
use radix_mir::{CapabilityGap, Lowerability, MirDiagnosticKind, MirProvider, ValidatedMir};

use crate::capability::{SLUG_POLICY, SLUG_UNSUPPORTED};

/// Report category for an unexpected unwind, distinct from unsupported MIR or host policy.
const SLUG_RUNTIME_PANIC: &str = "runtime-panic";
/// Report category for a classifier-imposed step stop, not a general capability verdict.
const SLUG_STEP_BUDGET: &str = "coverage-step-budget-exhausted";
/// Report category for a classifier-imposed cooperative deadline stop.
const SLUG_WALL_CLOCK: &str = "coverage-wall-clock-exceeded";

/// Maximum MIR basic-block visits for this classification, shared across called functions.
///
/// A stop means only that the observation budget was insufficient, not that the program loops
/// forever or that ordinary runner execution cannot complete it.
const RUN_TIER_STEP_BUDGET: u64 = 10_000_000;

/// Elapsed-time allowance checked at the first block and then every 1024 block visits.
///
/// The deadline starts after entry discovery and includes interpreter construction. It cannot
/// preempt native work, a long block, or cleanup after the execution loop stops.
const RUN_TIER_WALL_CLOCK: std::time::Duration = std::time::Duration::from_secs(10);

/// Private unwind payload separating deliberate script termination from a Rust panic.
#[derive(Debug)]
enum RunTierHostTrap {
    /// Requested process status; zero counts as completion, all other values as policy rejection.
    Exit(i32),
    /// Script-requested abort reason, retained in the policy rejection's shape.
    Abort(String),
}

/// Delegate selected host operations to a fresh buffer while trapping non-returning outcomes.
///
/// This is not a transparent forwarding host: unoverridden trait methods keep their defaults,
/// including refusal of raw byte I/O, partial stdout writes, and TTY probes. Diagnostic scribes,
/// text reads, providers, and direct process-state access delegate to the buffer. Raw routes
/// dispatch through `serve_route` with this wrapper so process exit cannot bypass its typed trap;
/// they do not use the buffer's cwd/environment route overrides or its input/output queues.
struct RunTierTrapHost<'a> {
    /// Captured diagnostic and default input/process state for this single observation.
    inner: &'a mut BufferHost,
}

impl Host for RunTierTrapHost<'_> {
    fn scribe(&mut self, kind: MirDiagnosticKind, text: &str) -> Result<(), RunnerError> {
        self.inner.scribe(kind, text)
    }

    fn read_line(&mut self) -> Result<Option<String>, RunnerError> {
        self.inner.read_line()
    }

    fn read_all(&mut self) -> Result<Option<String>, RunnerError> {
        self.inner.read_all()
    }

    fn abort(&mut self, reason: &str) -> ! {
        // This is control flow, not a panic diagnostic: resume_unwind bypasses the panic hook.
        std::panic::resume_unwind(Box::new(RunTierHostTrap::Abort(reason.to_owned())));
    }

    fn provider(&mut self, provider: &MirProvider) -> Result<Value, RunnerError> {
        self.inner.provider(provider)
    }

    fn exit(&mut self, code: i32) -> ! {
        // Do not call a real host exit or encode status in panic prose: the classifier needs it.
        std::panic::resume_unwind(Box::new(RunTierHostTrap::Exit(code)));
    }

    fn sermo_route(
        &mut self,
        route: &str,
        opener: &Value,
        span: Span,
    ) -> Option<Result<Vec<Value>, Value>> {
        crate::serve_route(self, route, opener, span)
    }

    fn argumenta(&self) -> Result<&[String], RunnerError> {
        self.inner.argumenta()
    }

    fn env_get(&self, name: &str) -> Result<Option<String>, RunnerError> {
        self.inner.env_get(name)
    }

    fn env_set(&mut self, name: &str, value: &str) -> Result<(), RunnerError> {
        self.inner.env_set(name, value)
    }

    fn cwd(&self) -> Result<String, RunnerError> {
        self.inner.cwd()
    }

    fn set_cwd(&mut self, path: &str) -> Result<(), RunnerError> {
        self.inner.set_cwd(path)
    }

    fn pid(&self) -> Result<i64, RunnerError> {
        self.inner.pid()
    }
}

/// Observe one execution of the explicit entry function under fixed classifier limits.
///
/// `validated` carries both the MIR program and its matching validation context. An absent
/// interner or explicit entry becomes a runner-error rejection; the function does not lower HIR
/// or perform a separate structural-capability preflight. It uses the entry runner's default
/// kernel-refusal policy, a fresh default [`BufferHost`], ten million basic-block visits shared
/// across calls, and a ten-second cooperative deadline starting after entry discovery. No script
/// arguments or stdin are seeded for direct host access. Raw routes instead see native process
/// state and can observe state left by earlier executions; this function installs no reset.
///
/// Normal completion and host `exit(0)` return [`Lowerability::Capable`]. The ordinary function
/// runner discards normal return values, so even an integer entry return is not interpreted as
/// a process exit status here. Nonzero host exits and aborts yield target-policy gaps. Runner
/// errors yield unsupported-shape gaps, with distinct slugs for the classifier's own step/deadline
/// stops; unexpected unwind payloads yield [`CapabilityGap::RuntimePanic`]. Every rejected outcome
/// here contains one gap, not a full inventory of everything the program might do.
///
/// Diagnostic output is discarded, not compared with expected text. Raw native routes may
/// perform real effects and block beyond the cooperative deadline. Only unwinding panics are
/// caught: process termination or an aborting panic cannot become a returned verdict. Deliberate
/// host traps bypass the panic hook; unexpected panics can still invoke the installed hook before
/// being caught. Neither kind of unwind rolls back external effects. A capable result describes
/// this execution only, not all inputs, paths, or hosts.
#[must_use]
pub fn classify_run_tier(validated: &ValidatedMir<'_>) -> Lowerability {
    classify_run_tier_with_policy(validated, RunnerKernelPolicy::Refuse)
}

/// Observe one entry execution while allowing compute-stage bodies to run sequentially.
///
/// This selects [`RunnerKernelPolicy::Execute`], removing the default compute-stage refusal and
/// interpreting those bodies like ordinary functions. It does not install a device dispatcher,
/// seed device invocation coordinates, or prove parallel/device behavior. All other entry
/// prerequisites, one-gap outcome mapping, limits, and host-effect caveats are those of
/// [`classify_run_tier`]. A successful observation covers only the bodies and paths reached.
#[must_use]
pub fn classify_run_tier_with_kernel_execution(validated: &ValidatedMir<'_>) -> Lowerability {
    classify_run_tier_with_policy(validated, RunnerKernelPolicy::Execute)
}

/// Run both public classifier modes through the same entry, host, and reporting boundary.
///
/// The validation token is borrowed unchanged. No host or runner state escapes for resumption;
/// only the verdict survives. Kernel policy changes admission of compute-stage bodies, not the
/// host's available effects or the limits, and there is no retry under a different policy.
fn classify_run_tier_with_policy(
    validated: &ValidatedMir<'_>,
    kernel_policy: crate::RunnerKernelPolicy,
) -> Lowerability {
    // The host and interpreter are created inside the unwind boundary and are never reused
    // afterward; catching a script trap must not turn it into a crash or resume partial state.
    // AssertUnwindSafe is not an assertion that effects roll back: shared leaves remain external
    // to this fresh interpreter, and the returned verdict makes no transactional guarantee.
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut host = BufferHost::default();
        let mut trap_host = RunTierTrapHost { inner: &mut host };
        let entry = crate::explicit_entry_id(validated)?;
        run_function_with_limits_and_kernel_policy(
            validated,
            entry,
            &mut trap_host,
            Some(RUN_TIER_STEP_BUDGET),
            Some(std::time::Instant::now() + RUN_TIER_WALL_CLOCK),
            kernel_policy,
        )
    }));

    match run {
        Ok(Ok(())) => Lowerability::Capable,
        Ok(Err(errors)) => classify_run_errors(&errors),
        Err(payload) => classify_panic_payload(payload.as_ref()),
    }
}

/// Collapse runner errors into one reporting gap, preferring a classifier-imposed stop.
///
/// The first step/deadline issue in error order wins, even if an unrelated error precedes it;
/// its message becomes the shape and its dedicated slug prevents a limit from looking like a
/// general capability failure. Otherwise only the first error's stable issue becomes the
/// shape, with `runner_failed` as the defensive fallback for an empty error slice.
fn classify_run_errors(errors: &[RunnerError]) -> Lowerability {
    for error in errors {
        // Match stable issues rather than diagnostic prose, and give an imposed stop priority
        // over an earlier ordinary error so the report does not overstate a capability refusal.
        let slug = match error.issue.as_str() {
            RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED => Some(SLUG_STEP_BUDGET),
            RUNNER_ISSUE_WALL_CLOCK_TIMEOUT => Some(SLUG_WALL_CLOCK),
            _ => None,
        };
        if let Some(slug) = slug {
            return Lowerability::Rejected(vec![CapabilityGap::UnsupportedMirShape {
                shape: error.message.clone(),
                slug,
            }]);
        }
    }
    let shape = errors
        .first()
        .map_or_else(|| "runner_failed".to_owned(), |error| error.issue.clone());
    Lowerability::Rejected(vec![CapabilityGap::UnsupportedMirShape {
        shape,
        slug: SLUG_UNSUPPORTED,
    }])
}

/// Distinguish typed host outcomes from all other caught unwinds.
///
/// A zero exit is completion; any other exit or intentional abort is a policy rejection. An
/// unrecognized payload is reported as [`CapabilityGap::RuntimePanic`], regardless of whether
/// its text resembles a host outcome, so a genuine crash cannot masquerade as a capability gap.
fn classify_panic_payload(payload: &(dyn std::any::Any + Send)) -> Lowerability {
    match payload.downcast_ref::<RunTierHostTrap>() {
        Some(RunTierHostTrap::Exit(0)) => Lowerability::Capable,
        Some(RunTierHostTrap::Exit(code)) => policy_reject(format!("runner exit: {code}")),
        Some(RunTierHostTrap::Abort(reason)) => policy_reject(format!("runner abort: {reason}")),
        None => Lowerability::Rejected(vec![CapabilityGap::RuntimePanic {
            shape: format!("runner panic: {}", panic_text(payload)),
            slug: SLUG_RUNTIME_PANIC,
        }]),
    }
}

/// Copy a string panic payload for reporting, with a fixed fallback for any other payload type.
///
/// Non-string payloads are not formatted or inspected beyond the typed host-trap check upstream.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_owned())
}

/// Wrap one intentional non-success script outcome in the shared target-policy report category.
fn policy_reject(shape: impl Into<String>) -> Lowerability {
    Lowerability::Rejected(vec![CapabilityGap::TargetPolicyRejection {
        shape: shape.into(),
        slug: SLUG_POLICY,
    }])
}

#[cfg(test)]
#[path = "run_tier_test.rs"]
mod tests;
