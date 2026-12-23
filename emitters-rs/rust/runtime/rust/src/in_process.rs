//! Thread-local in-process execution host for Faber-generated Rust programs.
//!
//! Pure-Faber emitter packages (`emitters/*`) emit ordinary standalone Rust programs
//! that read CLI arguments (`processus:argumenta`), read stdin (`consolum:hauri`,
//! `consolum:lege`, `consolum:desinit`), write stdout/stderr (`consolum:dic`,
//! `consolum:funde`, `consolum:mone`, `faber::stdout`), and terminate via
//! `processus:exi` / `faber::trap`.
//!
//! [`run_bytes`] executes such an entry point directly on the calling thread with
//! isolated `args`, `stdin`, `stdout`, `stderr`, and exit status — zero subprocess
//! spawn, zero `unsafe`, and full thread isolation for concurrent invocations.

use std::cell::RefCell;
use std::fmt;
use std::io::{self, BufRead, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind, panic_any};
use std::sync::Once;

use faber_leaf::{Arg, LeafError, Reply};

use crate::frame::{FrameStatus, error_facts_valor};
use crate::leaf::{deliver_reply, opener_args};
use crate::{Cancellation, SermoRequest, Valor};

/// Captured result of running a generated Faber program in-process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOutput {
    pub status: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Private unwind marker raised by `processus:exi` inside an active in-process session.
struct InProcessExit(i32);

static INSTALL_SILENT_EXIT_HOOK: Once = Once::new();

/// Wrap the current process panic hook once so intentional [`InProcessExit`] unwinds do
/// not print Rust's default `thread panicked at ...: Box<dyn Any>` noise to stderr, while
/// every genuine panic still delegates to the previous hook unchanged.
fn ensure_silent_exit_hook() {
    INSTALL_SILENT_EXIT_HOOK.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if info.payload().is::<InProcessExit>() {
                return;
            }
            prev(info);
        }));
    });
}

struct Session {
    args: Vec<String>,
    stdin: io::Cursor<Vec<u8>>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// Returns `true` when the current thread is executing inside [`run_bytes`] / [`run_reader`].
#[must_use]
pub(crate) fn is_active() -> bool {
    SESSION.with(|slot| slot.borrow().is_some())
}

/// Terminate the active in-process execution with `code` by unwinding to [`run_bytes`].
pub(crate) fn exit(code: i32) -> ! {
    ensure_silent_exit_hook();
    panic_any(InProcessExit(code));
}

/// Append bytes to the active session's stdout buffer, returning `true` when intercepted.
pub(crate) fn try_write_stdout_bytes(bytes: &[u8]) -> bool {
    SESSION.with(|slot| {
        if let Some(session) = slot.borrow_mut().as_mut() {
            session.stdout.extend_from_slice(bytes);
            true
        } else {
            false
        }
    })
}

/// Append formatted text to the active session's stdout buffer, returning `true` when intercepted.
pub(crate) fn try_write_stdout_fmt(arguments: fmt::Arguments<'_>, newline: bool) -> bool {
    SESSION.with(|slot| {
        if let Some(session) = slot.borrow_mut().as_mut() {
            let _ = session.stdout.write_fmt(arguments);
            if newline {
                session.stdout.push(b'\n');
            }
            true
        } else {
            false
        }
    })
}

/// Append bytes to the active session's stderr buffer, returning `true` when intercepted.
pub(crate) fn try_write_stderr_bytes(bytes: &[u8]) -> bool {
    SESSION.with(|slot| {
        if let Some(session) = slot.borrow_mut().as_mut() {
            session.stderr.extend_from_slice(bytes);
            true
        } else {
            false
        }
    })
}

/// Append formatted text to the active session's stderr buffer, returning `true` when intercepted.
pub(crate) fn try_write_stderr_fmt(arguments: fmt::Arguments<'_>, newline: bool) -> bool {
    SESSION.with(|slot| {
        if let Some(session) = slot.borrow_mut().as_mut() {
            let _ = session.stderr.write_fmt(arguments);
            if newline {
                session.stderr.push(b'\n');
            }
            true
        } else {
            false
        }
    })
}

/// Whether `route` is intercepted inline by an active in-process session.
#[must_use]
pub(crate) fn intercepts_route(route: &str) -> bool {
    is_active()
        && matches!(
            route,
            "processus:argumenta"
                | "processus:scriptum"
                | "consolum:hauri"
                | "consolum:hauriet"
                | "consolum:lege"
                | "consolum:leget"
                | "consolum:funde"
                | "consolum:dic"
                | "consolum:dicet"
                | "consolum:mone"
                | "consolum:monet"
                | "consolum:audit"
                | "consolum:loquitur"
                | "consolum:admonet"
                | "consolum:desinit"
                | "consolum:metire"
                | "consolum:raw"
                | "consolum:key"
        )
}

/// Serve one intercepted in-process route inline while holding the sermo lock.
pub(crate) fn serve_inline(
    request: &SermoRequest,
    cancellation: &Cancellation,
    mut send: impl FnMut(FrameStatus, Valor),
) {
    if cancellation.is_cancelled() {
        send(FrameStatus::Cancel, Valor::Nihil);
        return;
    }
    let args = opener_args(&request.opener);
    let reply = SESSION.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(session) = borrow.as_mut() else {
            return Err(LeafError::invalid_argument(
                "in_process",
                "no active in-process session",
            ));
        };
        serve_session(session, &request.route, &args)
    });
    match reply {
        Ok(reply) => deliver_reply(reply, send),
        Err(error) if error.kind() == faber_leaf::LeafErrorKind::Cancelled => {
            send(FrameStatus::Cancel, Valor::Nihil);
        }
        Err(error) => {
            let (kind, path) = error.facts();
            send(FrameStatus::Error, error_facts_valor(kind, path));
        }
    }
}

fn serve_session(session: &mut Session, route: &str, args: &[Arg]) -> Result<Reply, LeafError> {
    match route {
        "processus:argumenta" => Ok(Reply::Strs(session.args.clone())),
        "processus:scriptum" => Ok(Reply::Nil),
        "consolum:hauri" | "consolum:hauriet" => {
            let length = expect_int("consolum:hauri", args, 0, "byte_length")?;
            if length < 0 {
                return Err(LeafError::invalid_argument(
                    "consolum:hauri",
                    "byte_length must be non-negative",
                ));
            }
            if length > faber_leaf::stdio::MAX_STDIN_READ_BYTES {
                return Err(LeafError::invalid_argument(
                    "consolum:hauri",
                    format!(
                        "byte_length must be at most {} bytes",
                        faber_leaf::stdio::MAX_STDIN_READ_BYTES
                    ),
                ));
            }
            let length = usize::try_from(length).map_err(|_| {
                LeafError::invalid_argument("consolum:hauri", "byte_length is too large")
            })?;
            let mut buf = vec![0_u8; length];
            let read = session
                .stdin
                .read(&mut buf)
                .map_err(|err| LeafError::from_io("consolum:hauri", "", &err))?;
            buf.truncate(read);
            Ok(Reply::Bytes(buf))
        }
        "consolum:lege" | "consolum:leget" => {
            empty_ok("consolum:lege", args)?;
            let mut line = String::new();
            let read = session
                .stdin
                .read_line(&mut line)
                .map_err(|err| LeafError::from_io("consolum:lege", "", &err))?;
            if read > 0 && line.ends_with('\n') {
                line.pop();
                if line.ends_with('\r') {
                    line.pop();
                }
            }
            Ok(Reply::Str(line))
        }
        "consolum:desinit" => {
            empty_ok("consolum:desinit", args)?;
            let ended = session
                .stdin
                .fill_buf()
                .map_err(|err| LeafError::from_io("consolum:desinit", "", &err))?
                .is_empty();
            Ok(Reply::Bool(ended))
        }
        "consolum:funde" => {
            let bytes = expect_byte_list("consolum:funde", args)?;
            session.stdout.extend_from_slice(&bytes);
            Ok(Reply::Unit)
        }
        "consolum:dic" | "consolum:dicet" => {
            let msg = expect_str("consolum:dic", args, 0, "msg")?;
            session.stdout.extend_from_slice(msg.as_bytes());
            Ok(Reply::Unit)
        }
        "consolum:mone" | "consolum:monet" => {
            let msg = expect_str("consolum:mone", args, 0, "msg")?;
            session.stderr.extend_from_slice(msg.as_bytes());
            Ok(Reply::Unit)
        }
        "consolum:audit" => {
            empty_ok("consolum:audit", args)?;
            Ok(Reply::Bool(false))
        }
        "consolum:loquitur" => {
            empty_ok("consolum:loquitur", args)?;
            Ok(Reply::Bool(false))
        }
        "consolum:admonet" => {
            empty_ok("consolum:admonet", args)?;
            Ok(Reply::Bool(false))
        }
        "consolum:metire" => {
            empty_ok("consolum:metire", args)?;
            Ok(Reply::List(vec![Reply::Int(0), Reply::Int(0)]))
        }
        "consolum:raw" => Ok(Reply::Unit),
        "consolum:key" => {
            empty_ok("consolum:key", args)?;
            Ok(Reply::Nil)
        }
        _ => Err(LeafError::invalid_argument(
            "in_process",
            format!("unhandled in-process route `{route}`"),
        )),
    }
}

fn expect_str<'a>(
    route: &'static str,
    args: &'a [Arg],
    index: usize,
    name: &str,
) -> Result<&'a str, LeafError> {
    match args.get(index) {
        Some(Arg::Str(value)) => Ok(value),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be textus"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

fn expect_int(
    route: &'static str,
    args: &[Arg],
    index: usize,
    name: &str,
) -> Result<i64, LeafError> {
    match args.get(index) {
        Some(Arg::Int(value)) => Ok(*value),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be numerus"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

fn expect_byte_list(route: &'static str, args: &[Arg]) -> Result<Vec<u8>, LeafError> {
    match args {
        [Arg::Bytes(value)] => Ok(value.clone()),
        [] => Err(LeafError::invalid_argument(route, "missing data")),
        other => other
            .iter()
            .map(|arg| match arg {
                Arg::Int(value) => u8::try_from(*value)
                    .map_err(|_| LeafError::invalid_argument(route, "byte must be 0..=255")),
                _ => Err(LeafError::invalid_argument(route, "data must be list<b8>")),
            })
            .collect(),
    }
}

fn empty_ok(route: &'static str, args: &[Arg]) -> Result<(), LeafError> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(LeafError::invalid_argument(route, "unexpected arguments"))
    }
}

/// Run a generated Faber entry point `entry` on the current thread with captured
/// `args`, `stdin`, `stdout`, `stderr`, and exit status.
pub fn run_bytes(args: &[String], stdin: Vec<u8>, entry: impl FnOnce()) -> RunOutput {
    struct Restore(Option<Session>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SESSION.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }

    let previous = SESSION.with(|slot| {
        slot.borrow_mut().replace(Session {
            args: args.to_vec(),
            stdin: io::Cursor::new(stdin),
            stdout: Vec::new(),
            stderr: Vec::new(),
        })
    });
    let restore = Restore(previous);

    let outcome = crate::trap::isolated(|| catch_unwind(AssertUnwindSafe(entry)));

    let finished = SESSION.with(|slot| slot.borrow_mut().take());
    drop(restore);

    let (stdout, mut stderr) = match finished {
        Some(session) => (session.stdout, session.stderr),
        None => (Vec::new(), Vec::new()),
    };

    let status = match outcome {
        Ok(()) => 0,
        Err(payload) => {
            if let Some(exit) = payload.downcast_ref::<InProcessExit>() {
                exit.0
            } else if let Some(msg) = payload.downcast_ref::<String>() {
                let _ = writeln!(stderr, "error: {msg}");
                crate::contract::trap::EXIT_PROGRAM_LOGIC
            } else if let Some(msg) = payload.downcast_ref::<&'static str>() {
                let _ = writeln!(stderr, "error: {msg}");
                crate::contract::trap::EXIT_PROGRAM_LOGIC
            } else {
                let _ = writeln!(stderr, "error: in-process emitter panicked");
                crate::contract::trap::EXIT_PROGRAM_LOGIC
            }
        }
    };

    RunOutput {
        status,
        stdout,
        stderr,
    }
}

/// Run a generated Faber emitter entry point reading `stdin` only when the CLI
/// invocation actually consumes standard input (skipping `capabilities` and file paths).
pub fn run_reader(args: &[String], stdin: &mut dyn Read, entry: impl FnOnce()) -> RunOutput {
    let needs_stdin = match args.first().map(String::as_str) {
        Some("capabilities" | "--capabilities" | "-h" | "--help") | None => false,
        _ => match args.get(1).map(String::as_str) {
            None | Some("-") => true,
            Some(_) => false,
        },
    };
    let mut stdin_bytes = Vec::new();
    if needs_stdin && let Err(error) = stdin.read_to_end(&mut stdin_bytes) {
        return RunOutput {
            status: 66,
            stdout: Vec::new(),
            stderr: format!("error: failed to read stdin: {error}\n").into_bytes(),
        };
    }
    run_bytes(args, stdin_bytes, entry)
}
