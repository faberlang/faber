#![cfg(feature = "runner")]

//! Exit/abort traps so interpreted Faber can return an [`ExitCode`] without
//! terminating the embedder process.
//!
//! The runner ends a program through the [`Host`] methods `exit` and `abort`,
//! both of which never return; the hosts shipped with the runner terminate
//! the real process or panic. [`TrapHost`] overrides the two to raise
//! [`HostTrap`] as a panic payload instead, and [`run_trapped`] catches
//! exactly that payload and turns it back into an [`ExitCode`]. Any other
//! panic passes through untouched, so a genuine bug still crashes the way it
//! would without the trap.

use radix::module::mir::{Host, MirDiagnosticKind, MirProvider, RunnerError, Value, serve_route};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;

/// Control-flow trap raised when interpreted Faber calls `exi` or aborts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HostTrap {
    /// The requested process status (`processus:exi`).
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
/// exit.
pub(crate) struct TrapHost<'a> {
    /// The embedder's host; identical in behavior for every forwarded call.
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
/// to report with a backtrace.
fn panic_trap(trap: HostTrap) -> ! {
    std::panic::resume_unwind(Box::new(trap));
}

/// An [`ExitCode`] from an interpreted program's status. The eight-bit mask
/// matches how a Unix shell reports an exit: statuses 0 and 256 are the same
/// exit, and so is every multiple of 256.
pub(crate) fn exit_code_from_i32(code: i32) -> ExitCode {
    // WHY: Unix wait status uses the low eight bits of the exit code.
    // SAFETY: `& 0xff` confines the value to `u8` range before the cast.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let low = (code & 0xff) as u8;
    ExitCode::from(low)
}

/// Inverse of [`exit_code_from_i32`] for [`std::process::exit`]: the integer
/// status an [`ExitCode`] stands for. `ExitCode` exposes no accessor, so the
/// value is recovered by comparison; the final `1` is unreachable for any
/// code this module produces (every value is 0..=255).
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

/// The trap inside a panic payload, if the panic is one.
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
/// than [`HostTrap`]; callers resume it so real bugs keep crashing.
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
