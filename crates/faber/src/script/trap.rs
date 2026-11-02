#![cfg(feature = "runner")]

//! Convert nonreturning interpreter host exit/abort calls into returned process-style statuses.
//!
//! `TrapHost` borrows a caller-owned host and forwards ordinary methods, but raises a private
//! `HostTrap` payload for exit/abort. Native routes use the shared dispatcher on the wrapper,
//! not the inner host's route override, so route-based exit also reaches interception. Other
//! native routes can affect real resources independently of the host's buffered/virtual state.
//! Abort attempts a host stderr scribe before unwinding; returned write errors are ignored.
//!
//! `run_trapped` takes an `AssertUnwindSafe` unit-returning closure and returns an `ExitCode` for
//! completion or these exact payloads. An unrelated panic is returned intact for `script` to
//! resume. Exit normalizes to the low eight bits; abort uses the runtime reason classifier.
//! No compiler IR or side tables cross this boundary. Catching requires unwinding, does not
//! restore host state, and cannot intercept process abort or arbitrary native termination. This
//! module owns no files, execution budget, or subprocess orchestration; host/native effects
//! remain possible during the call.

use radix::module::mir::{Host, MirDiagnosticKind, MirProvider, RunnerError, Value, serve_route};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;

/// Private control-flow payload identified by Rust type, not a panic-message convention.
///
/// Produced with `resume_unwind` so ordinary exits do not invoke the panic hook. Only the script
/// catch boundary recognizes it; no caller should interpret arbitrary host panics as statuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HostTrap {
    /// Requested signed status before eight-bit normalization; zero means success, not absence.
    Exit(i32),
    /// Abort reason retained for runtime exit-class selection after `TrapHost::abort` attempted
    /// to report it. A returned host write failure does not prevent this trap.
    Abort(String),
}

/// Wraps a [`Host`] so script runners can return an [`ExitCode`] instead of
/// terminating the process. Every method forwards to the inner host
/// unchanged except `abort`, `exit`, and `sermo_route`: the first two raise
/// the trap, and route serving must stay on the wrapper so an interpreted
/// `processus:exi` reaches the trap rather than the inner host's process
/// exit. The inner host's custom `sermo_route` implementation is not called, even for
/// non-exit routes: the shared route dispatcher decides support instead. The wrapper borrows
/// state only for the run and does not undo I/O, environment, or working-directory changes.
/// Native route effects can bypass the inner host's virtual state, so a buffering or refusing
/// host does not sandbox this adapter. Forwarded results preserve the inner method's `None`,
/// empty-value, and error meanings; route results instead follow `serve_route`'s contract.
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

    /// Serve raw native routes through the wrapper rather than the inner host's override.
    /// Unrecognized routes remain `None`; leaf errors remain error-terminal data, not traps.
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

/// An [`ExitCode`] from an interpreted program's status. The eight-bit mask
/// matches how a Unix shell reports an exit: statuses 0 and 256 are the same
/// exit, and so is every multiple of 256. Negative inputs wrap by the same mask (`-1` is 255),
/// not by saturating or rejecting the request. This helper neither prints nor terminates.
pub(crate) fn exit_code_from_i32(code: i32) -> ExitCode {
    // Preserve only the process status byte, bounding negative and oversized inputs to u8
    // before narrowing rather than letting Rust's signedness conversion define the policy.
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
