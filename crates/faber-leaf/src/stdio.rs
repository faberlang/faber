//! Blocking console stream effects and tty probes/controls for `consolum:*`, using the process
//! standard streams directly.
//!
//! Positional `Arg` values select bounded byte reads, UTF-8 line reads, writes, or terminal probes;
//! handlers return [`Reply`] values or classified [`LeafError`] failures. There are no console
//! handles or execution-local buffers: the standard library's shared stdin buffer is used by both
//! byte and line input. Writes flush before success, but multiple writes are not promised to be
//! atomic with respect to other threads. The language's print statement is handled elsewhere.
//! Each route acquires/releases the relevant standard-stream access independently; separate
//! executions in one process do not get separate consoles or an atomic probe/read pair.
//!
//! An empty line read can mean EOF or a blank line. The non-consuming `desinit` probe distinguishes
//! them only while no other reader consumes stdin between calls. Both probing and reading may
//! block. Async-spelled aliases use the same blocking handlers and canonical error route names.
//! I/O errors return to the caller without diagnostics or rollback; line reads have no size bound.
//! See [`crate::serve`] for registration and `lib/norma/src/console.fab` for the wrapper that turns
//! the EOF probe into optional byte/line results. Direct leaf calls return empty data, not null.

#[cfg(test)]
#[path = "stdio_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use std::io::{self, BufRead, IsTerminal, Read, Write};

/// Largest accepted stdin byte-read request, in bytes: 1 MiB.
///
/// Applies to `consolum:hauri` and `consolum:hauriet`, not line reads or writes. Requests must
/// also be nonnegative; zero is accepted and returns empty bytes without consuming input. This
/// bounds the route's result allocation, not the shared stdin buffer's internal read-ahead, and
/// is not a limit on total input across successive calls.
pub const MAX_STDIN_READ_BYTES: i64 = 1024 * 1024;

/// The 20 exact route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "consolum:hauri",
    "consolum:hauriet",
    "consolum:lege",
    "consolum:leget",
    "consolum:funde",
    "consolum:scribe",
    "consolum:scribet",
    "consolum:dic",
    "consolum:dicet",
    "consolum:mone",
    "consolum:monet",
    "consolum:vide",
    "consolum:videbit",
    "consolum:audit",
    "consolum:loquitur",
    "consolum:admonet",
    "consolum:desinit",
    "consolum:metire",
    "consolum:raw",
    "consolum:key",
];

/// Whether `route` is an exact, case-sensitive registered console name; runs no handler.
///
/// A recognized route can still fail argument validation or host I/O. This query neither probes
/// terminal availability nor waits for stdin.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Dispatch a console operation, or return `None` for an unknown route without I/O.
///
/// `hauri` takes a byte count and returns one possibly short `Reply::Bytes` read; empty bytes
/// indicate EOF or a zero request. `lege` takes no arguments and returns a line without its LF
/// or CRLF ending. `funde` accepts a single `Arg::Bytes` or flattened byte-valued integers.
/// `scribe` and `dic` take text for stdout, with and without a newline; `mone` and `vide` both
/// write a text line to stderr without extra formatting. Text is written as UTF-8; line writes
/// add exactly one LF without platform newline translation. Successful writes return `Reply::Unit`.
///
/// No-argument predicates `audit`, `loquitur`, and `admonet` test stdin, stdout, and stderr for
/// terminal status. `desinit` blocks until stdin has data or ends, consuming nothing; `metire` reports
/// stdout size; `raw` and `key` are non-blocking terminal controls. `metire` returns `[columns, rows]`
/// for stdout or `[0, 0]` when it is not a terminal. `raw` toggles stdin raw mode, restoring the
/// mode captured before the first enable when disabled or at normal process exit. Non-terminal
/// stdin makes `raw` a successful no-op and `key` immediately returns null; a tty key probe reads
/// at most the bytes already available and never waits.
///
/// Async aliases elsewhere in this leaf run the same blocking handlers; these tty operations are
/// synchronous and do not wait for input.
///
/// Async aliases (`hauriet`, `leget`, `scribet`, `dicet`, `monet`, `videbit`) run the same blocking
/// handlers and report the canonical route in errors. No read deadline is imposed here.
///
/// Successful writes mean the host stream was flushed, not that another process consumed the
/// bytes. Probe-then-read is two separate calls: callers needing an unambiguous EOF distinction
/// must prevent competing readers for that interval.
///
/// # Errors
///
/// Known routes return `Some(Err(_))` for missing or wrongly typed arguments, byte counts outside
/// `0..=MAX_STDIN_READ_BYTES`, flattened bytes outside `0..=255`, invalid UTF-8 in line input, or
/// host I/O failures. Invalid UTF-8 is classified as `Io`, not replacement text. A failed read may
/// already have consumed input, and a failed write may already have emitted a prefix. Terminal-size
/// lookup failures instead become zero dimensions. I/O errors use an empty error path because no
/// filesystem path identifies these streams.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "consolum:hauri" | "consolum:hauriet" => read_bytes(args),
        "consolum:lege" | "consolum:leget" => read_line(args),
        "consolum:funde" => write_bytes(args),
        "consolum:scribe" | "consolum:scribet" => write_line(args),
        "consolum:dic" | "consolum:dicet" => write_partial(args),
        "consolum:mone" | "consolum:monet" => warn_line(args),
        "consolum:vide" | "consolum:videbit" => debug_line(args),
        "consolum:audit" => stdin_is_tty(args),
        "consolum:loquitur" => stdout_is_tty(args),
        "consolum:admonet" => stderr_is_tty(args),
        "consolum:desinit" => stdin_ended(args),
        "consolum:metire" => tty_size(args),
        "consolum:raw" => tty_raw(args),
        "consolum:key" => tty_key(args),
        _ => return None,
    };
    Some(result)
}

/// Borrow the required text slot; this helper does not enforce total argument count.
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

/// Require an integer slot; the caller applies route-specific range checks.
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

/// Require one boolean argument and no trailing arguments.
fn expect_bool(route: &'static str, args: &[Arg], name: &str) -> Result<bool, LeafError> {
    match args {
        [Arg::Bool(value)] => Ok(*value),
        [Arg::Bool(_), ..] => Err(LeafError::invalid_argument(route, "unexpected arguments")),
        [_, ..] => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be bool"),
        )),
        [] => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

/// Collect bytes from an opener that flattened a byte sequence into one
/// positional integer per byte, while still accepting a single `Arg::Bytes`.
/// No arguments means missing data; a single empty byte vector is an explicit empty write.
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

/// Refuse extra arguments on probes and line input instead of silently discarding them.
fn empty_ok(route: &'static str, args: &[Arg]) -> Result<(), LeafError> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(LeafError::invalid_argument(route, "unexpected arguments"))
    }
}

/// Flush all requested stdout bytes before returning unit; an error may follow a partial write.
/// No lock is retained across the `write_all`/`flush` pair, so flushing is an effect on the shared
/// stream rather than a message boundary or an acknowledgement from a consumer.
fn write_stdout(route: &'static str, bytes: &[u8]) -> Result<Reply, LeafError> {
    let mut out = io::stdout();
    out.write_all(bytes)
        .and_then(|()| out.flush())
        .map(|()| Reply::Unit)
        .map_err(|err| LeafError::from_io(route, "", &err))
}

/// Write `text` plus one newline to stderr and flush; a partial write is not rolled back.
fn write_stderr_line(route: &'static str, text: &str) -> Result<Reply, LeafError> {
    let mut err = io::stderr();
    err.write_all(text.as_bytes())
        .and_then(|()| err.write_all(b"\n"))
        .and_then(|()| err.flush())
        .map(|()| Reply::Unit)
        .map_err(|io_err| LeafError::from_io(route, "", &io_err))
}

/// One `read` from stdin, so a short answer is possible; EOF and a zero-length
/// request both return empty `bytes`. This is intentionally not `read_exact`: interactive input
/// or a pipe may provide fewer bytes without reaching EOF, and the route returns that progress.
fn read_bytes(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:hauri";
    let length = expect_int(ROUTE, args, 0, "byte_length")?;
    if length < 0 {
        return Err(LeafError::invalid_argument(
            ROUTE,
            "byte_length must be non-negative",
        ));
    }
    if length > MAX_STDIN_READ_BYTES {
        return Err(LeafError::invalid_argument(
            ROUTE,
            format!("byte_length must be at most {MAX_STDIN_READ_BYTES} bytes"),
        ));
    }
    let length = usize::try_from(length)
        .map_err(|_| LeafError::invalid_argument(ROUTE, "byte_length is too large"))?;
    let mut buf = vec![0_u8; length];
    let read = io::stdin()
        .lock()
        .read(&mut buf)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    buf.truncate(read);
    Ok(Reply::Bytes(buf))
}

/// Read UTF-8 from the shared stdin buffer; malformed text becomes a classified I/O error.
fn read_line(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:lege";
    empty_ok(ROUTE, args)?;
    let mut stdin = io::stdin().lock();
    read_line_from(&mut stdin)
        .map(Reply::Str)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))
}

/// Read a UTF-8 line, removing one LF and an immediately preceding CR when present.
/// A bare CR is retained. EOF before any bytes and a blank LF/CRLF line both return empty text;
/// an unterminated final line is returned intact. Buffering and I/O errors belong to `reader`.
fn read_line_from<R: BufRead>(reader: &mut R) -> io::Result<String> {
    let mut line = String::new();
    let read = reader.read_line(&mut line)?;
    // LF is the delimiter; strip CR only as part of CRLF so a standalone carriage return remains
    // user data. The returned string deliberately has no separate EOF bit; callers probe first.
    if read > 0 && line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    Ok(line)
}

/// Non-consuming end-of-input probe: blocks until a byte arrives or the
/// stream closes, then reports whether stdin has no more bytes. `fill_buf`
/// consumes nothing, so a following `read_line` still sees the pending input provided no other
/// reader runs between the calls. The stdin lock is released before this route returns.
fn stdin_ended(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:desinit";
    empty_ok(ROUTE, args)?;
    let mut stdin = io::stdin().lock();
    input_ended(&mut stdin)
        .map(Reply::Bool)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))
}

/// Inspect buffered availability without advancing; an empty buffer after refill means EOF.
fn input_ended<R: BufRead>(reader: &mut R) -> io::Result<bool> {
    Ok(reader.fill_buf()?.is_empty())
}

/// Preserve binary data exactly, including an explicitly supplied empty byte vector.
fn write_bytes(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:funde";
    let data = expect_byte_list(ROUTE, args)?;
    write_stdout(ROUTE, &data)
}

/// Add exactly one LF to stdout text, even if the supplied text already ends in a newline.
fn write_line(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:scribe";
    let msg = expect_str(ROUTE, args, 0, "msg")?;
    write_stdout(ROUTE, format!("{msg}\n").as_bytes())
}

/// Flush stdout text without adding a delimiter.
fn write_partial(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:dic";
    let msg = expect_str(ROUTE, args, 0, "msg")?;
    write_stdout(ROUTE, msg.as_bytes())
}

/// Write a plain stderr line for the warning route; no severity prefix is added.
fn warn_line(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:mone";
    let msg = expect_str(ROUTE, args, 0, "msg")?;
    write_stderr_line(ROUTE, msg)
}

/// Share stderr line behavior with warnings; debug output receives no special formatting.
fn debug_line(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:vide";
    let msg = expect_str(ROUTE, args, 0, "msg")?;
    write_stderr_line(ROUTE, msg)
}

/// Test stdin independently of the output streams.
fn stdin_is_tty(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:audit";
    empty_ok(ROUTE, args)?;
    Ok(Reply::Bool(io::stdin().is_terminal()))
}

/// Test the stream used by stdout writes and the terminal-size query.
fn stdout_is_tty(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:loquitur";
    empty_ok(ROUTE, args)?;
    Ok(Reply::Bool(io::stdout().is_terminal()))
}

/// Test stderr without requiring stdin or stdout to be a terminal.
fn stderr_is_tty(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:admonet";
    empty_ok(ROUTE, args)?;
    Ok(Reply::Bool(io::stderr().is_terminal()))
}

/// Terminal size of stdout as `[columns, rows]`. Zeroes when stdout is not a
/// terminal or the host cannot answer, so a monitor can read a degenerate size
/// instead of handling an error. This route never errors on a tty-less host.
fn tty_size(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:metire";
    empty_ok(ROUTE, args)?;
    let (columns, rows) = terminal_size();
    Ok(Reply::List(vec![Reply::Int(columns), Reply::Int(rows)]))
}

/// Query stdout dimensions with zeroes as the unavailable sentinel, not an error.
/// Dimensions are character cells (`ws_col`, `ws_row`); pixel dimensions are deliberately ignored.
#[cfg(unix)]
fn terminal_size() -> (i64, i64) {
    let mut size = libc::winsize {
        ws_col: 0,
        ws_row: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: TIOCGWINSZ expects a writable winsize pointer, and `size` is initialized, aligned,
    // and exclusively borrowed for the call. The request writes at most that struct; fd 1 needs
    // no Rust-owned object to remain alive. On failure we return zeroes without relying on the
    // contents of the output buffer.
    let status = unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &raw mut size) };
    if status != 0 {
        return (0, 0);
    }
    (i64::from(size.ws_col), i64::from(size.ws_row))
}

/// Non-Unix builds have no terminal-size query in this implementation.
#[cfg(not(unix))]
fn terminal_size() -> (i64, i64) {
    (0, 0)
}

#[cfg(unix)]
static RAW_TTY_MODE: std::sync::Mutex<Option<libc::termios>> = std::sync::Mutex::new(None);
#[cfg(unix)]
static RAW_EXIT_HOOK: std::sync::Once = std::sync::Once::new();

/// Toggle raw mode on stdin, retaining the original mode until it is restored.
fn tty_raw(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:raw";
    let on = expect_bool(ROUTE, args, "on")?;
    #[cfg(unix)]
    if io::stdin().is_terminal() {
        set_tty_raw(on).map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    }
    Ok(Reply::Unit)
}

/// Enter raw mode once; disabling restores the saved pre-raw settings.
#[cfg(unix)]
fn set_tty_raw(on: bool) -> io::Result<()> {
    let mut saved = RAW_TTY_MODE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if on {
        if saved.is_some() {
            return Ok(());
        }
        let mut storage = std::mem::MaybeUninit::<libc::termios>::uninit();
        // SAFETY: fd 0 is a terminal (checked by caller); storage is writable termios space.
        if unsafe { libc::tcgetattr(0, storage.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: tcgetattr initialized storage on success.
        let original = unsafe { storage.assume_init() };
        let mut raw = original;
        // SAFETY: cfmakeraw mutates only the supplied initialized termios value.
        unsafe { libc::cfmakeraw(&mut raw) };
        // SAFETY: raw is a valid initialized termios structure for fd 0.
        if unsafe { libc::tcsetattr(0, libc::TCSANOW, &raw) } != 0 {
            return Err(io::Error::last_os_error());
        }
        *saved = Some(original);
        RAW_EXIT_HOOK.call_once(|| {
            // SAFETY: callback has C ABI and reads only process-global saved terminal state.
            unsafe { libc::atexit(restore_tty_raw_at_exit) };
        });
        Ok(())
    } else if let Some(original) = saved.as_ref() {
        // SAFETY: original is the exact initialized terminal mode captured from fd 0.
        if unsafe { libc::tcsetattr(0, libc::TCSANOW, original) } != 0 {
            return Err(io::Error::last_os_error());
        }
        *saved = None;
        Ok(())
    } else {
        Ok(())
    }
}

#[cfg(unix)]
extern "C" fn restore_tty_raw_at_exit() {
    let Ok(mut saved) = RAW_TTY_MODE.lock() else {
        return;
    };
    if let Some(original) = saved.take() {
        // SAFETY: original was read from fd 0; best-effort restoration during process exit.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &original) };
    }
}

/// Read one key only if bytes are already pending on terminal stdin; pipes return no key.
fn tty_key(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "consolum:key";
    empty_ok(ROUTE, args)?;
    #[cfg(unix)]
    {
        if !io::stdin().is_terminal() {
            return Ok(Reply::Nil);
        }
        let mut descriptor = libc::pollfd {
            fd: 0,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: descriptor points to one initialized pollfd; timeout 0 never waits.
        if unsafe { libc::poll(&mut descriptor, 1, 0) } <= 0
            || descriptor.revents & libc::POLLIN == 0
        {
            return Ok(Reply::Nil);
        }
        let mut byte = 0_u8;
        // SAFETY: byte is writable and poll reported stdin readable.
        let count = unsafe { libc::read(0, (&raw mut byte).cast(), 1) };
        if count < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::WouldBlock {
                return Ok(Reply::Nil);
            }
            return Err(LeafError::from_io(ROUTE, "", &error));
        }
        return if count == 0 {
            Ok(Reply::Nil)
        } else {
            Ok(Reply::Str(char::from(byte).to_string()))
        };
    }
    #[cfg(not(unix))]
    Ok(Reply::Nil)
}
