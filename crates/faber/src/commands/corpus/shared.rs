//! Shared manifest, discovery, bounded-child and JSONL utilities used by corpus and perf.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::fs::{self, DirEntry};
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

const DRAIN_GRACE: Duration = Duration::from_secs(2);

/// Parse a strict TOML document with context. Callers' `deny_unknown_fields` schemas reject typos.
pub(in crate::commands) fn parse_toml<T: DeserializeOwned>(
    text: &str,
    context: &str,
) -> Result<T, String> {
    toml::from_str(text).map_err(|error| format!("{context}: {error}"))
}

/// List one directory in deterministic name order for all suite/case discovery paths.
pub(in crate::commands) fn directory_entries(path: &Path) -> io::Result<Vec<DirEntry>> {
    let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    Ok(entries)
}

/// Write JSON result rows as newline-delimited JSON to a destination.
pub(in crate::commands) fn write_jsonl<T: Serialize>(
    path: &Path,
    rows: &[T],
) -> Result<(), String> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    let mut file =
        fs::File::create(path).map_err(|error| format!("{}: {error}", path.display()))?;
    for row in rows {
        serde_json::to_writer(&mut file, row).map_err(|error| error.to_string())?;
        file.write_all(b"\n").map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// A child step that failed to spawn/poll or exceeded its execution/pipe-drain deadline.
pub(in crate::commands) enum ChildError {
    /// The process could not be spawned or polled; carrying the io::Error
    /// keeps the "cannot start" phrasing distinct from a case verdict.
    Io(io::Error),
    /// The exceeded bound and any captured output with a reap status. Cleanup attempts to kill
    /// the child/group; retained bytes let batched executors identify completed work.
    Timeout(Duration, Option<Output>),
}

impl ChildError {
    /// The row-level phrasing of the failure: `what` names the step ("interpreter",
    /// "Rust emit", …), so a timeout says which bound was exceeded.
    pub(in crate::commands) fn describe(&self, what: &str) -> String {
        match self {
            Self::Io(error) => format!("cannot start {what}: {error}"),
            Self::Timeout(limit, _partial) => {
                format!("timeout: {what} did not finish within {}s", limit.as_secs())
            }
        }
    }

    /// Output collected before timeout cleanup completed, if the direct child was reaped.
    /// `None` means an I/O error or no reap status, not necessarily that the pipes were empty.
    #[cfg(any(test, feature = "corpus-rust"))]
    pub(in crate::commands) fn partial_output(&self) -> Option<&Output> {
        match self {
            Self::Timeout(_, output) => output.as_ref(),
            Self::Io(_) => None,
        }
    }

    /// Whether the child exceeded its wall-clock bound, even if reaping failed.
    pub(in crate::commands) fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout(..))
    }
}

/// Messages from detached pipe readers to the bounded collector. Each stream preserves its own
/// chunk order; there is no ordering guarantee between stdout and stderr.
pub(super) enum DrainMessage {
    /// Bytes from stream index 0 (stdout) or 1 (stderr); no other index is valid.
    Data(usize, Vec<u8>),
    /// That stream stopped reading, either at EOF, after a read error, or with no pipe supplied.
    Closed(usize),
}

/// Capture both output streams while waiting for a child, with a wall-clock deadline.
///
/// Replaces the command's stdin/stdout/stderr configuration. On Unix the child leads a fresh
/// process group; timeout cleanup attempts to kill the group and direct child. Other platforms
/// use the process-tree fallback below. Drain threads prevent full pipes from blocking the child,
/// but captured bytes are kept in memory with no size cap. Pipe read errors end that stream and
/// are not surfaced as `ChildError::Io`.
///
/// # Errors
///
/// Spawn/poll errors return `ChildError::Io`; exceeding the child or pipe-closure deadline returns
/// `Timeout`, retaining partial output when a reap status is available. Cleanup is best-effort,
/// not a guarantee that detached descendants die. Drain grace can extend beyond `limit`, including
/// a fresh grace floor after observing normal child exit, so `limit` is not a strict return bound.
pub(in crate::commands) fn run_bounded(
    command: &mut Command,
    stdin: Stdio,
    limit: Duration,
) -> Result<Output, ChildError> {
    run_bounded_with_input(command, stdin, None, limit)
}

/// Run a bounded child, optionally supplying source on its standard input.
pub(in crate::commands) fn run_bounded_with_input(
    command: &mut Command,
    stdin: Stdio,
    input: Option<&str>,
    limit: Duration,
) -> Result<Output, ChildError> {
    command
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    let mut child = command.spawn().map_err(ChildError::Io)?;
    if let Some(source) = input
        && let Some(mut pipe) = child.stdin.take()
    {
        let source = source.to_owned();
        std::thread::spawn(move || {
            use std::io::Write;
            let _ = pipe.write_all(source.as_bytes());
        });
    }
    let (drained, receiver) = mpsc::channel();
    drain(child.stdout.take(), 0, drained.clone());
    drain(child.stderr.take(), 1, drained);
    let deadline = Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                kill_process_group(child.id());
                child.kill().ok();
                let status = child.wait().ok();
                let mut parts = [None, None];
                let mut closed = [false, false];
                collect_drains(
                    &receiver,
                    &mut parts,
                    &mut closed,
                    Instant::now() + DRAIN_GRACE,
                );
                let partial = status.map(|status| Output {
                    status,
                    stdout: parts[0].take().unwrap_or_default(),
                    stderr: parts[1].take().unwrap_or_default(),
                });
                return Err(ChildError::Timeout(limit, partial));
            }
            Ok(None) => thread::sleep(Duration::from_millis(2)),
            Err(error) => {
                kill_process_group(child.id());
                child.kill().ok();
                child.wait().ok();
                return Err(ChildError::Io(error));
            }
        }
    };
    // The deadline stays in force past the direct child's exit: a descendant that
    // inherited a pipe keeps it open, so joining the drain threads could block
    // until that descendant exits on its own. A parent that only observes the exit
    // after the deadline still needs a fresh grace floor for in-flight drain sends;
    // with the deadline still ahead of that floor the bound is unchanged.
    let mut parts = [None, None];
    let mut closed = [false, false];
    let collected = deadline.max(Instant::now() + DRAIN_GRACE);
    if collect_drains(&receiver, &mut parts, &mut closed, collected) {
        return Ok(Output {
            status,
            stdout: parts[0].take().unwrap_or_default(),
            stderr: parts[1].take().unwrap_or_default(),
        });
    }
    // Pipes still open at the deadline. Kill the group — the leader's pgid stays
    // valid while any member lives — then reap the child and give the drains a
    // short grace. A descendant that called `setsid` escapes the kill and can
    // still hold a pipe, so the detached drain threads are abandoned rather than
    // joined; dropping the receiver makes their final send fail harmlessly.
    kill_process_group(child.id());
    child.wait().ok();
    collect_drains(
        &receiver,
        &mut parts,
        &mut closed,
        Instant::now() + DRAIN_GRACE,
    );
    Err(ChildError::Timeout(
        limit,
        Some(Output {
            status,
            stdout: parts[0].take().unwrap_or_default(),
            stderr: parts[1].take().unwrap_or_default(),
        }),
    ))
}

/// Read each child pipe on its own detached thread so a chatty child cannot fill it
/// and stall. `which` must be 0 for stdout or 1 for stderr, matching `collect_drains`' arrays.
/// `None` sends only `Closed`. Chunks are forwarded as they arrive, preserving useful progress
/// messages when a bounded process is killed before its pipes reach EOF. Read errors are treated
/// like EOF; a dropped receiver ends the reader when its next send fails.
fn drain(pipe: Option<impl Read + Send + 'static>, which: usize, drained: Sender<DrainMessage>) {
    thread::spawn(move || {
        if let Some(mut pipe) = pipe {
            let mut buffer = [0_u8; 16_384];
            loop {
                match pipe.read(&mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(count) => {
                        if drained
                            .send(DrainMessage::Data(which, buffer[..count].to_vec()))
                            .is_err()
                        {
                            return;
                        }
                    }
                }
            }
        }
        drained.send(DrainMessage::Closed(which)).ok();
    });
}

/// Collect stream chunks into caller-owned buffers until both readers stop or waiting expires.
/// Existing buffers/closure flags are preserved so timeout cleanup can continue collection. A true
/// result means two `Closed` messages arrived, not that reads were error-free. Buffered messages
/// can still be consumed after `deadline`; false includes channel disconnection as well as timeout.
/// The channel must carry only stream indices 0 and 1, or array indexing panics.
pub(super) fn collect_drains(
    receiver: &Receiver<DrainMessage>,
    parts: &mut [Option<Vec<u8>>; 2],
    closed: &mut [bool; 2],
    deadline: Instant,
) -> bool {
    while !closed[0] || !closed[1] {
        let remaining = deadline.saturating_duration_since(Instant::now());
        match receiver.recv_timeout(remaining) {
            Ok(DrainMessage::Data(which, bytes)) => {
                parts[which].get_or_insert_with(Vec::new).extend(bytes);
            }
            Ok(DrainMessage::Closed(which)) => {
                closed[which] = true;
                parts[which].get_or_insert_with(Vec::new);
            }
            Err(_) => return false,
        }
    }
    true
}

/// Kill every process in `leader`'s process group: the child was made its own
/// group leader at spawn, so the negated pgid reaches its descendants too
/// (a build tool's compiler, a shell's children). The standard library has
/// no way to signal a process group, so this shells out to the external
/// `kill` binary rather than take a libc dependency for one call. Failures
/// are ignored: a group that is already gone is the common case, and the
/// caller still reaps the direct child.
#[cfg(unix)]
fn kill_process_group(leader: u32) {
    Command::new("kill")
        .args(["-KILL", "--"])
        .arg(format!("-{leader}"))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok();
}

/// The non-Unix fallback of the group kill: `taskkill /T` walks the child's
/// process tree. Failures are ignored for the same reason as on Unix.
#[cfg(not(unix))]
fn kill_process_group(leader: u32) {
    Command::new("taskkill")
        .args(["/F", "/T", "/PID"])
        .arg(leader.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok();
}
