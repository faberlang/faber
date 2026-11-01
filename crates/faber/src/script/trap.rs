#![cfg(feature = "runner")]

//! Adapt nonreturning interpreter exit/abort calls into returned process-style statuses.
//!
//! `TrapHost` borrows a caller-owned host and forwards ordinary I/O/capabilities, but raises a
//! private `HostTrap` unwind payload for exit/abort. Native routes are served on the wrapper so
//! route-based exit cannot bypass interception. Abort text is reported through the inner host
//! before unwinding; failed reporting does not replace the abort. No other state is rolled back.
//!
//! `run_trapped` accepts an unwind-safe closure, catches only this payload, and returns an
//! `ExitCode` or an unrelated panic payload. Its caller in `script` must resume foreign panics.
//! Explicit exit uses the low eight bits; abort uses the runtime contract's reason classifier.
//! Trapping requires unwinding and cannot catch a process abort or arbitrary native termination.
//! This module launches no subprocess and owns no files or execution budget.

use radix::module::mir::{Host, MirDiagnosticKind, MirProvider, RunnerError, Value, serve_route};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;

/// Control-flow trap raised when interpreted Faber calls `exi` or aborts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HostTrap {
    /// Requested signed process status before the low-eight-bit normalization (`processus:exi`).
    Exit(i32),
    /// The abort reason text, already reported on the host's stderr channel
    /// by `TrapHost::abort`.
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
pub(crate) struct TrapHost<'a> {
    /// Host receiving forwarded operations; its nonreturning exit/abort and custom route
    /// method are deliberately bypassed, while its output/errors otherwise remain observable.
    pub inner: &'a mut dyn Host,
}

impl Host for TrapHost<'_> {
    fn scribe(&mut self, kind: MirDiagnosticKind, text: &str) -> Result<(), RunnerError> {
        self.inner.scribe(kind, text)
    }

    fn read_line(&mut self) -> Result<Option<String>, RunnerError> {
        self.inner.read_line()
    }

    fn abort(&mut self, reason: &str) -> ! {
        // WHY: the trap unwinds before the inner host's own `abort` can print,
        // so report the reason on the host's stderr channel (`Mone`) here,
        // matching `StdioHost::abort`'s `abort: {reason}` convention.
        // A failed stderr write cannot change the abort, so it is dropped.
        self.inner
            .scribe(MirDiagnosticKind::Mone, &format!("abort: {reason}"))
            .ok();
        panic_trap(HostTrap::Abort(reason.to_owned()));
    }

    fn provider(&mut self, provider: &MirProvider) -> Result<Value, RunnerError> {
        self.inner.provider(provider)
    }

    fn sermo_route(
        &mut self,
        route: &str,
        opener: &Value,
        span: radix::module::lexer::Span,
    ) -> Option<Result<Vec<Value>, Value>> {
        // WHY: serve through `self` so `processus:exi` reaches `TrapHost::exit`
        // (the exit trap), not the inner host's process exit.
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

/// Raise `trap` by resuming an unwind. `resume_unwind` rather than `panic!`
/// keeps the default panic hook quiet: the trap is control flow, not a bug
/// to report with a backtrace. The caller must already be inside the script's catch boundary;
/// otherwise this payload escapes like any other unwind. Destructors run during the unwind.
fn panic_trap(trap: HostTrap) -> ! {
    std::panic::resume_unwind(Box::new(trap));
}

/// An [`ExitCode`] from an interpreted program's status. The eight-bit mask
/// matches how a Unix shell reports an exit: statuses 0 and 256 are the same
/// exit, and so is every multiple of 256.
pub(crate) fn exit_code_from_i32(code: i32) -> ExitCode {
    // WHY: Unix wait status uses the low eight bits of the exit code.
    // The mask bounds negative and oversized input to `u8` range before the narrowing cast.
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

/// Clone a recognized control-flow payload; `None` leaves an unrelated panic for its caller.
/// Downcasting uses Rust type identity rather than matching a panic message.
fn trap_from_payload(payload: &(dyn Any + Send)) -> Option<HostTrap> {
    payload.downcast_ref::<HostTrap>().cloned()
}

/// Run interpreted Faber until completion, explicit exit, or abort.
///
/// Normal completion is success; an exit trap maps to its masked status; an
/// abort trap maps to the exit class the runtime contract gives the abort's
/// reason (the reason itself was already printed by `TrapHost::abort`).
///
/// Returns a foreign panic payload when the closure panics for a reason other
/// than `HostTrap`; callers must resume it so failures are not silently converted to success.
/// Side effects before either kind of unwind remain visible. `AssertUnwindSafe` is supplied
/// by the caller: this boundary does not prove that partially mutated host state can be reused.
/// The abort reason selects the shared runtime exit class; ordinary abort text has already
/// been reported, while this catcher itself prints nothing.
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
                    // `TrapHost::abort` already wrote `abort: <reason>` to stderr.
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
