//! Run one build-time evaluation in a forked child process under a wall-clock budget.
//!
//! The CLIF runtime ends the process on a trap (`mori`, a failed bound, a division failure) and
//! nothing interrupts a body that never returns, so a compiler that ran the JIT image in its own
//! process would die or hang on a bad initializer. The child inherits the already-emitted image
//! (code mappings survive `fork`), runs the closure, and hands its result back as bytes over a
//! pipe; the parent classifies how the child ended:
//!
//! - bytes written and a zero exit: the result (or the closure's own refusal text);
//! - any other exit or a signal: a failure whose message is the last line the runtime wrote to the
//!   child's stderr (`error: <trap>` or `abort: <reason>`, prefix stripped);
//! - still running at the budget: the child is killed and the run timed out.
//!
//! The child's stdout is `/dev/null` (buffered program output is not forwarded) and its stderr is
//! a pipe the parent reads. The child never returns into the caller's stack: its body is guarded
//! against unwinding and it always leaves through `_exit`. Fork in a multi-threaded process leaves
//! only async-signal-safe calls guaranteed in the child; the runtime and allocator used here are
//! the platform's fork-aware ones, and a child that wedges is bounded by the budget. The caller
//! serializes runs. Non-unix hosts have no isolation and refuse by name.

use std::time::Duration;

/// How an isolated evaluation ended.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) enum Outcome {
    /// The closure's bytes, written by a child that exited cleanly.
    Bytes(Vec<u8>),
    /// The child ended abnormally (a runtime trap, an abort, a crash); the message names why.
    Failed(String),
    /// The child was still running when the budget elapsed and was killed.
    TimedOut,
    /// Isolation is unavailable on this host.
    Unavailable(String),
}

/// Run `child` in a forked process and classify its end. `child` returns the bytes to hand back.
#[cfg(unix)]
pub(super) fn run_isolated(budget: Duration, child: impl FnOnce() -> Vec<u8>) -> Outcome {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::time::Instant;

    // SAFETY: plain pipe/fork/dup2/poll/read/kill/waitpid/_exit calls on descriptors this
    // function creates; the child leaves only through `_exit`.
    unsafe {
        let mut payload = [0; 2];
        let mut errors = [0; 2];
        if libc::pipe(payload.as_mut_ptr()) != 0 {
            return Outcome::Unavailable("pipe failed".to_owned());
        }
        if libc::pipe(errors.as_mut_ptr()) != 0 {
            libc::close(payload[0]);
            libc::close(payload[1]);
            return Outcome::Unavailable("pipe failed".to_owned());
        }
        let pid = libc::fork();
        if pid < 0 {
            for fd in [payload[0], payload[1], errors[0], errors[1]] {
                libc::close(fd);
            }
            return Outcome::Unavailable("fork failed".to_owned());
        }
        if pid == 0 {
            libc::close(payload[0]);
            libc::close(errors[0]);
            libc::dup2(errors[1], 2);
            let null = libc::open(c"/dev/null".as_ptr(), libc::O_WRONLY);
            if null >= 0 {
                libc::dup2(null, 1);
            }
            let bytes = catch_unwind(AssertUnwindSafe(child)).unwrap_or_default();
            let mut written = 0;
            while written < bytes.len() {
                let n = libc::write(payload[1], bytes[written..].as_ptr().cast(), bytes.len() - written);
                if n <= 0 {
                    libc::_exit(3);
                }
                written += n.unsigned_abs();
            }
            libc::_exit(if bytes.is_empty() { 4 } else { 0 });
        }
        libc::close(payload[1]);
        libc::close(errors[1]);

        let deadline = Instant::now() + budget;
        let mut fds = [payload[0], errors[0]];
        let mut buffers: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let mut timed_out = false;
        while fds.iter().any(|fd| *fd >= 0) {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                timed_out = true;
                break;
            };
            let mut polls = fds.map(|fd| libc::pollfd { fd, events: libc::POLLIN, revents: 0 });
            let wait = i32::try_from(remaining.as_millis().max(1)).unwrap_or(i32::MAX);
            if libc::poll(polls.as_mut_ptr(), 2, wait) < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            for index in 0..2 {
                if polls[index].revents == 0 || fds[index] < 0 {
                    continue;
                }
                let mut chunk = [0_u8; 8192];
                let n = libc::read(fds[index], chunk.as_mut_ptr().cast(), chunk.len());
                if n > 0 {
                    buffers[index].extend_from_slice(&chunk[..n.unsigned_abs()]);
                } else if n == 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                    libc::close(fds[index]);
                    fds[index] = -1;
                }
            }
        }
        for fd in fds.into_iter().filter(|fd| *fd >= 0) {
            libc::close(fd);
        }
        if timed_out {
            libc::kill(pid, libc::SIGKILL);
        }
        let mut status = 0;
        while libc::waitpid(pid, &raw mut status, 0) < 0 {
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                break;
            }
        }
        if timed_out {
            return Outcome::TimedOut;
        }
        let [bytes, stderr] = buffers;
        if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0 && !bytes.is_empty() {
            return Outcome::Bytes(bytes);
        }
        Outcome::Failed(failure_message(&stderr, status))
    }
}

/// The message of an abnormal end: the runtime's last stderr line without its `error: ` or
/// `abort: ` prefix, else a description of the exit status.
#[cfg(unix)]
fn failure_message(stderr: &[u8], status: i32) -> String {
    let text = String::from_utf8_lossy(stderr);
    if let Some(line) = text.lines().rev().find(|line| !line.trim().is_empty()) {
        let line = line.trim();
        return line
            .strip_prefix("error: ")
            .or_else(|| line.strip_prefix("abort: "))
            .unwrap_or(line)
            .to_owned();
    }
    if libc::WIFSIGNALED(status) {
        return format!("evaluation ended on signal {}", libc::WTERMSIG(status));
    }
    format!("evaluation ended with exit status {}", libc::WEXITSTATUS(status))
}

/// Without `fork` there is no isolation: refuse by name instead of running unguarded.
#[cfg(not(unix))]
pub(super) fn run_isolated(_budget: Duration, _child: impl FnOnce() -> Vec<u8>) -> Outcome {
    Outcome::Unavailable("build-time evaluation needs a unix host to isolate the run".to_owned())
}
