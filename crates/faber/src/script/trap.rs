#![cfg(feature = "runner")]

//! Unwind boundary for returning interpreted exit/abort requests to the script caller.
//!
//! `TrapHost` borrows the caller's host, forwarding ordinary operations but replacing its
//! nonreturning exit/abort methods with a private `HostTrap` payload. Raw native routes use the
//! shared dispatcher on the wrapper so route-based exit reaches interception too; the inner
//! host's custom route policy is bypassed. Other native routes can affect real resources.
//! Abort attempts a host stderr scribe first and ignores returned write errors.
//!
//! `run_trapped` executes one `AssertUnwindSafe` unit closure. Completion yields success; only
//! the exact trap type becomes an `ExitCode`. Exit keeps the low eight bits, while abort uses
//! the runtime reason classifier. Foreign panic payloads return intact for the parent `script`
//! module to resume. Expected traps use `resume_unwind` and do not invoke the panic hook; foreign
//! panics keep their usual hook behavior. The adapter never changes the process-wide hook.
//!
//! No compiler IR, side tables, files, or execution limits are owned here. Interception requires
//! unwinding and runs stack destructors, but does not undo host effects or make partially changed
//! state safe to reuse. Process abort, termination without unwinding, and a panic during unwind
//! cannot be converted to returned script statuses. This is control-flow adaptation, not isolation.

use radix::module::mir::{Host, MirDiagnosticKind, MirProvider, RunnerError, Value, serve_route};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;

/// Private control-flow payload identified by Rust type, not a panic-message convention.
///
/// Produced with `resume_unwind` so ordinary exits do not invoke the panic hook. Only the script
/// catch boundary recognizes it; no caller should interpret arbitrary host panics as statuses.
/// The owned abort string survives destruction of the runner's frames and temporary source data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HostTrap {
    /// Requested signed status before eight-bit normalization; zero means success, not absence.
    Exit(i32),
    /// Abort reason retained for runtime exit-class selection after `TrapHost::abort` attempted
    /// to report it. A returned host write failure does not prevent this trap. An empty string
    /// is still an abort and receives the ordinary program-logic exit class.
    Abort(String),
}

/// Borrow a [`Host`] while converting its nonreturning control operations to private unwinds.
///
/// All host methods except `abort`, `exit`, and `sermo_route` forward unchanged. The first two
/// raise a trap; shared route serving must stay on the wrapper so `processus:exi` cannot invoke
/// the inner host's process exit. The inner host's custom route implementation is not called,
/// even for non-exit routes: the shared dispatcher decides support instead. Native effects can
/// bypass buffered or virtual host state, so a restrictive host does not sandbox this adapter.
/// Forwarded results preserve the inner method's `None`, empty-value, and error meanings; route
/// results follow `serve_route`'s contract. Mutations and external effects are never rolled back.
///
/// Call exit/abort only beneath `run_trapped` when a returned status is required. Outside that
/// boundary the private payload unwinds to the embedding caller, not a `RunnerError` result.
pub(crate) struct TrapHost<'a> {
    /// Exclusively borrowed host for direct operations during a run; no ownership is taken.
    /// Its exit/abort and custom route methods are bypassed, but abort reporting uses its scribe.
    /// Forwarded operations can mutate it even when the enclosing script later fails.
    pub inner: &'a mut dyn Host,
}

// Keep direct capability defaults out of this adapter: forwarding preserves the inner host's
// own unsupported/EOF/empty-value contracts. Only nonreturning control and raw routing differ.
impl Host for TrapHost<'_> {
    fn scribe(&mut self, kind: MirDiagnosticKind, text: &str) -> Result<(), RunnerError> {
        self.inner.scribe(kind, text)
    }

    fn read_line(&mut self) -> Result<Option<String>, RunnerError> {
        self.inner.read_line()
    }

    /// Attempt the usual abort report before unwinding with its reason.
    ///
    /// A returned scribe error is discarded so it cannot replace the abort's status. If the
    /// scribe itself panics, that foreign panic escapes instead; an abort trap is not yet raised.
    fn abort(&mut self, reason: &str) -> ! {
        // Interception bypasses the inner abort method, including its reporting. Use the same
        // stderr channel and text convention as StdioHost without invoking its process exit.
        self.inner
            .scribe(MirDiagnosticKind::Mone, &format!("abort: {reason}"))
            .ok();
        panic_trap(HostTrap::Abort(reason.to_owned()));
    }

    fn provider(&mut self, provider: &MirProvider) -> Result<Value, RunnerError> {
        self.inner.provider(provider)
    }

    /// Serve raw native routes on the wrapper, bypassing the inner host's route override.
    ///
    /// `None` means unserved. `Some(Ok(items))` contains ordered reply items (possibly none), and
    /// `Some(Err(data))` is an error terminal's payload, not a runner error or an abort trap.
    /// A valid `processus:exi` request unwinds instead of returning any of those results.
    fn sermo_route(
        &mut self,
        route: &str,
        opener: &Value,
        span: radix::module::lexer::Span,
    ) -> Option<Result<Vec<Value>, Value>> {
        // Shared dispatch must receive self so processus:exi calls our exit trap. Passing the
        // inner host would allow StdioHost to terminate the process before the catcher sees it.
        serve_route(self, route, opener, span)
    }

    fn write_stdout_raw(&mut self, text: &str) -> Result<(), RunnerError> {
        self.inner.write_stdout_raw(text)
    }

    fn write_stdout_bytes(&mut self, bytes: &[u8]) -> Result<(), RunnerError> {
        self.inner.write_stdout_bytes(bytes)
    }

    fn read_all(&mut self) -> Result<Option<String>, RunnerError> {
        self.inner.read_all()
    }

    fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>, RunnerError> {
        self.inner.read_bytes(len)
    }

    fn stdin_is_tty(&self) -> Result<bool, RunnerError> {
        self.inner.stdin_is_tty()
    }

    fn stdout_is_tty(&self) -> Result<bool, RunnerError> {
        self.inner.stdout_is_tty()
    }

    fn stderr_is_tty(&self) -> Result<bool, RunnerError> {
        self.inner.stderr_is_tty()
    }

    /// Stop the current run without invoking the inner host's process termination or panic hook.
    /// Status normalization is deferred to the catcher, after the unwind has run destructors.
    fn exit(&mut self, code: i32) -> ! {
        panic_trap(HostTrap::Exit(code));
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

/// Raise an owned control-flow payload without invoking the panic hook.
///
/// `resume_unwind`, unlike `panic!`, does not report expected exit/abort as a bug or backtrace.
/// The caller must already be inside the script catch boundary; otherwise this payload escapes
/// like any other unwind. Stack destructors run, but double panics and non-unwinding process
/// termination cannot be recovered by the adapter.
fn panic_trap(trap: HostTrap) -> ! {
    std::panic::resume_unwind(Box::new(trap));
}

/// Convert a signed host status to an eight-bit [`ExitCode`], without printing or terminating.
///
/// Zero and every multiple of 256 become success. Negative inputs wrap by the same mask (`-1`
/// becomes 255), rather than saturating or failing. This is the adapter's explicit status policy,
/// not a claim about how every operating system represents a native process status.
pub(crate) fn exit_code_from_i32(code: i32) -> ExitCode {
    // Apply the script status policy before narrowing; the cast cannot discard any remaining
    // high bits or change a negative value after this mask.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let low = (code & 0xff) as u8;
    ExitCode::from(low)
}

/// Recover an [`ExitCode`] as the integer expected by [`std::process::exit`].
///
/// Matches every eight-bit status by comparison because `ExitCode` exposes no integer accessor.
/// Returns 0 for success, 1 for failure, and the matching value for 2 through 255. A status not
/// matching any of those values falls back to 1; all statuses this module constructs match.
/// This is pure conversion and does not exit, print, or inspect an operating-system wait status.
pub fn raw_exit_code(code: ExitCode) -> i32 {
    if code == ExitCode::SUCCESS {
        return 0;
    }
    if code == ExitCode::FAILURE {
        return 1;
    }
    for value in 2..=255 {
        if code == ExitCode::from(value) {
            return i32::from(value);
        }
    }
    1
}

/// Clone a recognized payload without taking ownership of the caught panic box.
///
/// Downcasting uses Rust type identity, not panic text. `None` means a foreign payload; borrowing
/// rather than consuming the box lets `run_trapped` return that exact box for resuming the panic.
fn trap_from_payload(payload: &(dyn Any + Send)) -> Option<HostTrap> {
    payload.downcast_ref::<HostTrap>().cloned()
}

/// Execute a unit closure once, distinguishing interpreted control from foreign panics.
///
/// Normal completion is success; an exit trap maps to its masked status; an abort trap maps to
/// the exit class selected by the runtime contract's `abort_exit_class`. A recognized fault code
/// at the start of the reason followed by a space can select a fault-specific class; ordinary
/// text uses program-logic class 70. Abort reporting was attempted before the trap, so this
/// catcher must not report it a second time.
///
/// Side effects before either kind of unwind remain visible. `AssertUnwindSafe` is supplied by
/// the caller: this boundary does not prove that partially mutated host state can be reused.
/// A normally returning closure gives success regardless of any runner `Result` it discarded;
/// `script::run_with_session` preserves that result on a separate error path.
///
/// # Errors
///
/// Returns the original foreign panic payload when the closure unwinds with any type other than
/// `HostTrap`. The caller must resume it rather than silently treating an internal/host panic as
/// program success. This catcher prints nothing and does not invoke the panic hook again.
/// A host panic during abort reporting is foreign too: the abort payload has not yet been raised.
pub(crate) fn run_trapped<F>(run: AssertUnwindSafe<F>) -> Result<ExitCode, Box<dyn Any + Send>>
where
    F: FnOnce(),
{
    match catch_unwind(run) {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(payload) => {
            if let Some(trap) = trap_from_payload(payload.as_ref()) {
                match trap {
                    HostTrap::Exit(code) => Ok(exit_code_from_i32(code)),
                    // Reporting was attempted before unwinding; classification alone belongs here.
                    HostTrap::Abort(reason) => Ok(ExitCode::from(
                        radix::module::runtime_contract::trap::abort_exit_class(&reason),
                    )),
                }
            } else {
                Err(payload)
            }
        }
    }
}
