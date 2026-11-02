#![cfg(feature = "runner")]

//! Unwind adapter between nonreturning interpreter control and returned script statuses.
//!
//! `TrapHost` borrows a host, forwards direct I/O/capabilities, and raises typed `HostTrap`
//! payloads for exit/abort instead of calling the inner host's terminating methods. Abort
//! reporting is attempted first; native routes use the shared dispatcher on the wrapper so
//! route-based exit reaches the same trap. Other native effects are not confined to the host.
//!
//! `run_trapped` executes a caller-asserted unwind-safe unit closure and inspects caught panics
//! by payload type, not message. Completion returns success, exit returns its low eight bits,
//! and abort returns the runtime reason classifier's status. An unrelated payload is returned
//! unchanged for `script::run_with_session` to resume. The catch boundary must enclose execution;
//! it establishes no rollback or host-state recovery invariant. Destructors run during unwind.
//!
//! No files, subprocesses, or execution budgets are owned here, though forwarded host operations
//! and native routes can expose real process effects. Process abort/termination is not catchable.

use radix::module::mir::{Host, MirDiagnosticKind, MirProvider, RunnerError, Value, serve_route};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;

/// Typed control-flow payload shared only by the script host and its catch boundary.
///
/// Constructing a value does not unwind; `panic_trap` raises it without the panic hook. Only
/// this Rust type is recognized as interpreted control, so message-like foreign panics cannot
/// be mistaken for successful exit. The payload owns its data across interpreter-frame teardown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HostTrap {
    /// Requested signed status before eight-bit normalization; zero means success, not absence.
    Exit(i32),
    /// Owned abort reason after a best-effort `Mone` scribe by `TrapHost::abort`.
    /// The text is retained for exit-class selection even if that scribe returned an error.
    Abort(String),
}

/// Borrow a [`Host`] while intercepting interpreted exit/abort as unwind control flow.
///
/// Direct methods forward arguments, results, optional values, and errors unchanged except
/// `exit`, `abort`, and `sermo_route`. Exit and abort raise `HostTrap` without invoking the inner
/// methods; host-specific bookkeeping such as `BufferHost::last_abort` is therefore bypassed.
/// The caller must enclose execution in `run_trapped` and abandon the interrupted invocation.
///
/// Routes use `serve_route` on this wrapper, never the inner host's custom route handler, even
/// for non-exit routes. Only route-based exit is redirected to a host method by that dispatcher;
/// other native routes can bypass direct host buffers, virtual environment/cwd, and capability
/// refusals. This wrapper is not an effect filter or sandbox and does not restore host/process
/// state after error or unwind.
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

    /// Attempt the usual abort diagnostic, then unwind with the owned reason.
    ///
    /// A returned scribe error is discarded so it cannot replace the requested abort status.
    /// A scribe panic still escapes before `HostTrap` is raised and remains a foreign panic.
    fn abort(&mut self, reason: &str) -> ! {
        // Calling the inner abort would terminate or raise an unrecognized host panic. Match
        // StdioHost's text via its diagnostic channel instead; the catcher must not print again.
        // Mone is stderr for the supplied hosts, but a custom host owns its channel mapping.
        self.inner
            .scribe(MirDiagnosticKind::Mone, &format!("abort: {reason}"))
            .ok();
        panic_trap(HostTrap::Abort(reason.to_owned()));
    }

    fn provider(&mut self, provider: &MirProvider) -> Result<Value, RunnerError> {
        self.inner.provider(provider)
    }

    /// Serve native routes with this wrapper as their exit target, ignoring custom host routing.
    /// `None` means unserved; an empty successful vector is a served reply without content, and
    /// `Some(Err(value))` is error-terminal data rather than a `RunnerError`.
    fn sermo_route(
        &mut self,
        route: &str,
        opener: &Value,
        span: radix::module::lexer::Span,
    ) -> Option<Result<Vec<Value>, Value>> {
        // Forwarding to inner.sermo_route would let processus:exi terminate the real process.
        // The shared dispatcher must see self so it calls the intercepted Host::exit.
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

    /// Unwind with the requested signed status; normalization belongs to the catch boundary.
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

/// Normalize any signed status to an eight-bit [`ExitCode`], without performing process exit.
///
/// Computes `code & 0xff`, so 0 and 256 both mean success, -1 becomes 255, and larger values
/// wrap modulo 256 rather than failing a range check. This is the adapter's portable encoding
/// choice, matching the low-byte status commonly observed by Unix shells.
pub(crate) fn exit_code_from_i32(code: i32) -> ExitCode {
    // Bound negative and oversized input before narrowing so conversion cannot depend on
    // platform-specific signed exit-status handling.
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
/// Ordinary completion yields `Ok(ExitCode::SUCCESS)`; a caught exit yields its low eight bits.
/// A caught abort yields the shared runtime reason classifier's class, not a runner error:
/// reasons beginning with a recognized fault-code prefix select that fault's class, and other
/// reasons select the program-logic class (70). Abort reporting was already attempted by the
/// host; this catcher prints nothing. Nonzero exits and aborts are successful status transport.
///
/// The caller supplies `AssertUnwindSafe` because execution may borrow mutable host/error state.
/// It must not resume interrupted interpreter frames or infer that partial host mutations are
/// safe to reuse. No rollback, error rendering, deadline, or step limit is introduced here.
/// Fallible runner results must be retained separately because the closure itself returns unit.
///
/// # Errors
/// Returns the original panic box for any payload other than `HostTrap`. The caller must resume
/// that unwind rather than treating it as ordinary completion or an interpreted status.
///
/// # Panics
/// Catches unwinding panics only. Process abort/exit and a second panic during unwind cannot be
/// converted to a result. A normally raised panic invokes its hook before being caught;
/// resuming an unwind does not invoke that hook again.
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
                    // Reporting was attempted before unwind; classification must still use
                    // the reason even if that write failed. Do not emit a duplicate here.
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
