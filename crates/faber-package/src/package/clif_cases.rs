//! Cranelift JIT execution of `faber test` cases, one forked process per attempt.
//!
//! The JIT runtime owns its process: a trap, an `abort`, or a failed `assert` ends the process
//! with a sysexits status after flushing, and its output channels are process-wide. A case run
//! therefore cannot share the test command's process. Each attempt forks a child that builds the
//! image for that case's function (the lowering classifies and lowers only what the case reaches,
//! so a refusal names a shape the case can execute), redirects its stdout and stderr to unlinked
//! temporary files, runs the image, and exits with the program's status. The parent waits under
//! the attempt's deadline, kills an overrun child, and turns the exit status and captured streams
//! into a [`proba::Attempt`].
//!
//! Building in the child also isolates a compiler panic: it ends that attempt as a refusal, never
//! the run. A body the JIT cannot lower is `Refused` by name; nothing here falls back to another
//! engine, and a child that ends for any reason other than a clean return is a failure, never a
//! pass.
//!
//! The child inherits the parent's analyzed program by fork; no source is re-read or re-analyzed.
//! The parent remains single-threaded at every `fork` call: even when running up to `--jobs`
//! children concurrently, forking and `waitpid` reaping happen on the single parent thread.

#[cfg(unix)]
use std::fs::File;
use std::io::Write;
#[cfg(unix)]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

use proba::{Attempt, AttemptVerdict, CaseExecutor, TestCase};
use radix_mir::MirFunctionId;

/// Exit status a child uses to say it refused to run: its image could not be built.
///
/// It sits beside the sysexits classes the runtime uses (64 through 78) without colliding with
/// them, and the refusal text is the child's last stderr line, prefixed [`REFUSAL_PREFIX`].
const REFUSED_STATUS: i32 = 125;

/// Prefix of the child's refusal line on stderr.
const REFUSAL_PREFIX: &str = "faber test refused: ";

/// Status for a child that panicked outside the program (a Rust panic in the runtime or lowering).
const INTERNAL_STATUS: i32 = 70;

/// How the child turns a case's function into a running image. It runs in the forked child and
/// never returns: it runs the image, or exits with [`REFUSED_STATUS`] after printing the reason.
pub type ChildRun<'a> = dyn Fn(MirFunctionId) -> std::convert::Infallible + 'a;

/// Executes proba cases by forking a JIT child per attempt.
pub struct JitCaseExecutor<'a> {
    /// Finds the merged MIR function for a case, or `None` when linking did not produce one.
    function_for: Box<dyn Fn(&TestCase) -> Option<MirFunctionId> + 'a>,
    /// Builds and runs one case's image inside the child.
    child: Box<ChildRun<'a>>,
}

impl<'a> JitCaseExecutor<'a> {
    /// Build an executor from a case-to-function lookup and the child's build-and-run step.
    pub fn new(
        function_for: impl Fn(&TestCase) -> Option<MirFunctionId> + 'a,
        child: impl Fn(MirFunctionId) -> std::convert::Infallible + 'a,
    ) -> Self {
        Self {
            function_for: Box::new(function_for),
            child: Box::new(child),
        }
    }
}

impl CaseExecutor for JitCaseExecutor<'_> {
    fn run_attempt(&mut self, case: &TestCase, timeout: Option<Duration>) -> Attempt {
        let Some(function) = (self.function_for)(case) else {
            return Attempt::without_output(AttemptVerdict::Refused(format!(
                "proba case {:?} has no lowered MIR function (def #{})",
                case.name, case.def_id.0
            )));
        };
        match run_in_child(&*self.child, function, timeout) {
            Ok(attempt) => attempt,
            Err(reason) => Attempt::without_output(AttemptVerdict::Refused(reason)),
        }
    }
}

/// Build the JIT image for `function` and run it, or exit the process with the refusal status.
///
/// Called in the forked child. `emit` is the lowering step (host or device); a decline or a
/// compiler panic is reported on stderr and ends the child as [`REFUSED_STATUS`].
pub fn run_image_or_refuse(
    emit: impl FnOnce() -> Result<radix_mir_clif::JitProgram, String>,
) -> std::convert::Infallible {
    run_image_with_capability_provider_or_refuse(|| emit().map(|program| (program, None)))
}

/// Like [`run_image_or_refuse`], installing the returned optional session capability provider
/// after startup reset and clearing it on exit or unwind.
pub fn run_image_with_capability_provider_or_refuse(
    emit: impl FnOnce() -> Result<
        (
            radix_mir_clif::JitProgram,
            Option<faber_leaf_core::machine_capability::CapabilityProvider>,
        ),
        String,
    >,
) -> std::convert::Infallible {
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(emit));
    let (program, capability_provider) = match built {
        Ok(Ok(pair)) => pair,
        Ok(Err(reason)) => refuse(&reason),
        Err(payload) => refuse(&format!(
            "the compiler panicked: {}",
            panic_text(payload.as_ref())
        )),
    };
    // SAFETY: `incipit` is the `faber_clif_incipit` this image was emitted with, an `(arena) ->
    // i32` C-ABI function that stays callable while `program` lives, and
    // `run_program_with_capability_provider` installs the root arena, resets runtime state, and
    // scopes the provider after startup reset. The child owns its process, so the runtime's
    // process-wide state is not shared with anything else.
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        faber_rt_clif::run_program_with_capability_provider(
            Vec::new(),
            None,
            capability_provider,
            program.incipit(),
        )
    }))
    .unwrap_or(INTERNAL_STATUS);
    exit_child(status)
}

/// Run an already-compiled `(arena) -> i32` JIT entry inside the forked child after running
/// per-child runtime setup (such as installing host tensors or attaching a fresh CPU worker pool
/// session), or exit with [`REFUSED_STATUS`] if setup declines or panics. Never returns.
///
/// # Safety
///
/// `entry` must be a finalized `(arena) -> i32` C-ABI entry pointer from a live `JitBundle` whose
/// code and supplied runtime symbols stay valid for the life of this forked child process.
pub unsafe fn run_precompiled_or_refuse(
    entry: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    setup: impl FnOnce() -> Result<(), String>,
) -> std::convert::Infallible {
    unsafe { run_precompiled_with_capability_provider_or_refuse(entry, || setup().map(|()| None)) }
}

/// Like [`run_precompiled_or_refuse`], installing the returned optional session capability
/// provider after startup reset and clearing it on exit or unwind.
///
/// # Safety
///
/// Same safety contract as [`run_precompiled_or_refuse`].
pub unsafe fn run_precompiled_with_capability_provider_or_refuse(
    entry: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    setup: impl FnOnce() -> Result<
        Option<faber_leaf_core::machine_capability::CapabilityProvider>,
        String,
    >,
) -> std::convert::Infallible {
    let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(setup));
    let capability_provider = match prepared {
        Ok(Ok(provider)) => provider,
        Ok(Err(reason)) => refuse(&reason),
        Err(payload) => refuse(&format!(
            "the runtime panicked: {}",
            panic_text(payload.as_ref())
        )),
    };
    // SAFETY: caller guarantees `entry` is a finalized C-ABI `(arena) -> i32` entry whose backing
    // `JitBundle` remains live in this child process, and `run_program_with_capability_provider`
    // installs the root arena, resets runtime state, and scopes the provider after startup reset.
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        faber_rt_clif::run_program_with_capability_provider(
            Vec::new(),
            None,
            capability_provider,
            entry,
        )
    }))
    .unwrap_or(INTERNAL_STATUS);
    exit_child(status)
}

/// Print the refusal line and end the child with the refusal status.
fn refuse(reason: &str) -> ! {
    let mut stderr = std::io::stderr();
    drop(writeln!(
        stderr,
        "{REFUSAL_PREFIX}{}",
        reason.replace('\n', " ")
    ));
    exit_child(REFUSED_STATUS)
}

/// Stack for the thread a case runs on: far above the 2 MiB spawn default, so a deeply recursive
/// body meets the runtime's own recursion limit before it meets the end of its stack.
#[cfg(unix)]
const CASE_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Run `child` on a thread created after the fork and wait for it, never returning.
///
/// The forked child inherits the parent's threading state without the parent's kernel objects:
/// the main thread's parker was created in the parent, so parking on it in the child crashes the
/// process (the CPU device session waits on its workers, which parks). A thread started after the
/// fork has a parker of its own. The main thread only joins it, and a join is a plain
/// `pthread_join` that parks nothing.
#[cfg(unix)]
fn run_on_fresh_thread(child: &ChildRun<'_>, function: MirFunctionId) -> ! {
    /// The child closure and function, moved to the new thread.
    struct Handoff<'a>(&'a ChildRun<'a>, MirFunctionId);
    // SAFETY: the forked child has exactly one thread besides this one, and this thread does
    // nothing but join it, so the borrowed state is never touched from two threads at once.
    unsafe impl Send for Handoff<'_> {}
    impl Handoff<'_> {
        fn run(self) {
            enter_child(self.0, self.1)
        }
    }
    let handoff = Handoff(child, function);
    // SAFETY: the new thread borrows `child`, which outlives it: this function never returns
    // until the thread has ended (and the thread itself ends the process).
    let spawned = unsafe {
        std::thread::Builder::new()
            .stack_size(CASE_STACK_BYTES)
            .spawn_unchecked(move || handoff.run())
    };
    match spawned {
        Ok(handle) => {
            drop(handle.join());
            exit_child(INTERNAL_STATUS)
        }
        Err(error) => refuse(&format!("cannot start the test thread: {error}")),
    }
}

/// Hand the child process to `child`, which never returns.
#[cfg(unix)]
#[allow(unreachable_code)] // `Infallible` makes the empty match the whole body
fn enter_child(child: &ChildRun<'_>, function: MirFunctionId) -> ! {
    match child(function) {}
}

/// End the child without running the parent's inherited destructors or atexit handlers.
fn exit_child(status: i32) -> ! {
    drop(std::io::stdout().flush());
    drop(std::io::stderr().flush());
    #[cfg(unix)]
    // SAFETY: `_exit` ends this process immediately; nothing runs afterward.
    unsafe {
        libc::_exit(status)
    }
    #[cfg(not(unix))]
    std::process::exit(status)
}

/// The text of a caught panic payload, when it is a string.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .unwrap_or_else(|| "an unknown panic".to_owned())
}

/// How a child ended.
#[cfg(unix)]
enum Ended {
    /// It exited with this status.
    Exited(i32),
    /// A signal ended it.
    Signaled(i32),
    /// It outlived its deadline and was killed.
    TimedOut,
}

/// One forked case attempt specification for [`run_attempts_parallel`].
#[derive(Debug, Clone, Copy)]
pub struct ForkAttemptSpec {
    /// Lowered MIR function ID to execute inside the forked child.
    pub function: MirFunctionId,
    /// Optional wall-clock deadline for this attempt.
    pub timeout: Option<Duration>,
}

/// Active forked child tracked by the single-threaded parent poll loop.
#[cfg(unix)]
struct InFlightChild {
    /// Caller's index into the input `specs` slice.
    index: usize,
    /// Child process ID returned by `fork`.
    pid: libc::pid_t,
    /// Unlinked capture file for child stdout.
    out: File,
    /// Unlinked capture file for child stderr.
    err: File,
    /// Monotonic start instant for per-case wall timing.
    started: Instant,
    /// Wall deadline when the attempt carries a timeout.
    deadline: Option<Instant>,
}

/// Fork one child for `function`, returning the tracked handle on the parent side.
#[cfg(unix)]
fn fork_case_child(
    child: &ChildRun<'_>,
    index: usize,
    function: MirFunctionId,
    timeout: Option<Duration>,
) -> Result<InFlightChild, String> {
    let out = tempfile::tempfile().map_err(|error| format!("cannot capture stdout: {error}"))?;
    let err = tempfile::tempfile().map_err(|error| format!("cannot capture stderr: {error}"))?;
    let null =
        File::open("/dev/null").map_err(|error| format!("cannot open /dev/null: {error}"))?;
    // Nothing the parent buffered may be written twice, once by each process.
    drop(std::io::stdout().flush());
    drop(std::io::stderr().flush());
    let started = Instant::now();
    let deadline = timeout.and_then(|limit| started.checked_add(limit));
    // SAFETY: the parent is single-threaded here (both serial and multi-child runs fork and reap
    // strictly on the parent thread), so the child may keep running arbitrary Rust code after the
    // fork. The child redirects its three standard descriptors and diverges through `child`, which
    // ends in `_exit`.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(format!(
            "cannot start a test process: {}",
            std::io::Error::last_os_error()
        ));
    }
    if pid == 0 {
        // SAFETY: the descriptors are open files owned by this process.
        unsafe {
            libc::dup2(null.as_raw_fd(), 0);
            libc::dup2(out.as_raw_fd(), 1);
            libc::dup2(err.as_raw_fd(), 2);
        }
        run_on_fresh_thread(child, function)
    }
    Ok(InFlightChild {
        index,
        pid,
        out,
        err,
        started,
        deadline,
    })
}

/// Convert a child's terminal status and captured output files into a [`proba::Attempt`].
#[cfg(unix)]
fn attempt_from_ended(ended: Ended, out: &mut File, err: &mut File) -> Attempt {
    let stdout = read_lines(out);
    let mut stderr = read_lines(err);

    let verdict = match ended {
        Ended::TimedOut => AttemptVerdict::TimedOut,
        Ended::Signaled(signal) => AttemptVerdict::Failed(format!(
            "the test process was terminated by signal {signal}"
        )),
        Ended::Exited(0) => AttemptVerdict::Completed,
        Ended::Exited(status) => {
            let last = stderr.last().cloned();
            match last {
                Some(line) if status == REFUSED_STATUS && line.starts_with(REFUSAL_PREFIX) => {
                    stderr.pop();
                    let reason = line.trim_start_matches(REFUSAL_PREFIX).to_owned();
                    return Attempt {
                        verdict: AttemptVerdict::Refused(reason),
                        stdout,
                        stderr,
                    };
                }
                Some(line) if line.starts_with("abort: ") || line.starts_with("error: ") => {
                    stderr.pop();
                    let message = line
                        .strip_prefix("abort: ")
                        .or_else(|| line.strip_prefix("error: "))
                        .unwrap_or(&line)
                        .to_owned();
                    AttemptVerdict::Failed(message)
                }
                _ => {
                    AttemptVerdict::Failed(format!("the test process exited with status {status}"))
                }
            }
        }
    };
    Attempt {
        verdict,
        stdout,
        stderr,
    }
}

/// Convert a POSIX `waitpid` status integer into [`Ended`].
#[cfg(unix)]
fn ended_from_status(status: i32) -> Ended {
    if libc::WIFSIGNALED(status) {
        Ended::Signaled(libc::WTERMSIG(status))
    } else {
        Ended::Exited(libc::WEXITSTATUS(status))
    }
}

/// Kill and reap every remaining in-flight child so no orphan process survives early termination.
#[cfg(unix)]
fn kill_and_reap_all(in_flight: &mut Vec<InFlightChild>) {
    for active in in_flight.drain(..) {
        let mut status = 0;
        // SAFETY: `active.pid` is this process's own child; the wait reaps it.
        unsafe {
            libc::kill(active.pid, libc::SIGKILL);
            libc::waitpid(active.pid, &raw mut status, 0);
        }
    }
}

/// Run up to `jobs` forked case attempts concurrently from the single-threaded parent.
///
/// Each element of `specs` corresponds to one case; `None` reports a setup refusal immediately
/// without forking. `on_complete(index, result, elapsed_ms)` is invoked on the parent thread as
/// each attempt finishes; returning `true` stops spawning new children and kills/reaps all
/// remaining in-flight children (for `--fail-fast`).
#[cfg(unix)]
pub fn run_attempts_parallel(
    child: &ChildRun<'_>,
    specs: &[Option<ForkAttemptSpec>],
    jobs: usize,
    mut on_complete: impl FnMut(usize, Result<Attempt, String>, u128) -> bool,
) {
    let max_jobs = jobs.max(1);
    let mut in_flight: Vec<InFlightChild> = Vec::with_capacity(max_jobs.min(specs.len()));
    let mut next_idx = 0usize;
    let mut pause = Duration::from_micros(100);

    while next_idx < specs.len() || !in_flight.is_empty() {
        while in_flight.len() < max_jobs && next_idx < specs.len() {
            let idx = next_idx;
            next_idx += 1;
            let Some(spec) = specs[idx] else {
                if on_complete(
                    idx,
                    Err("proba case has no lowered MIR function".to_owned()),
                    0,
                ) {
                    kill_and_reap_all(&mut in_flight);
                    return;
                }
                continue;
            };
            match fork_case_child(child, idx, spec.function, spec.timeout) {
                Ok(active) => in_flight.push(active),
                Err(reason) => {
                    if on_complete(idx, Err(reason), 0) {
                        kill_and_reap_all(&mut in_flight);
                        return;
                    }
                }
            }
        }

        if in_flight.is_empty() {
            break;
        }

        let mut progressed = false;

        // Drain every child owned by this run that has already exited without blocking.
        let mut idx = 0usize;
        while idx < in_flight.len() {
            let pid = in_flight[idx].pid;
            let mut status = 0;
            // SAFETY: `pid` is a direct child owned by this run and `status` is a valid out
            // pointer. Polling each owned PID avoids reaping sibling threads' children when
            // concurrent tests run in the same process.
            let waited = unsafe { libc::waitpid(pid, &raw mut status, libc::WNOHANG) };
            if waited == pid {
                progressed = true;
                let mut finished = in_flight.swap_remove(idx);
                let elapsed = finished.started.elapsed().as_millis();
                let attempt = attempt_from_ended(
                    ended_from_status(status),
                    &mut finished.out,
                    &mut finished.err,
                );
                if on_complete(finished.index, Ok(attempt), elapsed) {
                    kill_and_reap_all(&mut in_flight);
                    return;
                }
            } else {
                idx += 1;
            }
        }

        // Enforce per-child wall deadlines on remaining active children.
        let now = Instant::now();
        let mut idx = 0usize;
        while idx < in_flight.len() {
            if in_flight[idx].deadline.is_some_and(|limit| now >= limit) {
                progressed = true;
                let mut timed_out = in_flight.swap_remove(idx);
                let mut status = 0;
                // SAFETY: `timed_out.pid` is this process's own child; the wait reaps it.
                unsafe {
                    libc::kill(timed_out.pid, libc::SIGKILL);
                    libc::waitpid(timed_out.pid, &raw mut status, 0);
                }
                let elapsed = timed_out.started.elapsed().as_millis();
                let attempt =
                    attempt_from_ended(Ended::TimedOut, &mut timed_out.out, &mut timed_out.err);
                if on_complete(timed_out.index, Ok(attempt), elapsed) {
                    kill_and_reap_all(&mut in_flight);
                    return;
                }
            } else {
                idx += 1;
            }
        }

        if progressed {
            pause = Duration::from_micros(100);
        } else if !in_flight.is_empty() {
            std::thread::sleep(pause);
            pause = (pause * 2).min(Duration::from_millis(5));
        }
    }
}

/// Non-Unix hosts lack `fork`-based process isolation for JIT test attempts.
#[cfg(not(unix))]
pub fn run_attempts_parallel(
    _child: &ChildRun<'_>,
    specs: &[Option<ForkAttemptSpec>],
    _jobs: usize,
    mut on_complete: impl FnMut(usize, Result<Attempt, String>, u128) -> bool,
) {
    for (idx, spec) in specs.iter().enumerate() {
        let reason = if spec.is_some() {
            "isolated JIT test execution requires a Unix host (fork is unavailable on this platform)"
                .to_owned()
        } else {
            "proba case has no lowered MIR function".to_owned()
        };
        if on_complete(idx, Err(reason), 0) {
            return;
        }
    }
}

/// Fork a child that runs `function`'s case, wait for it under `timeout`, and read its streams.
///
/// # Errors
///
/// Returns the reason the attempt could not be set up (temporary files or the fork failed).
#[cfg(unix)]
fn run_in_child(
    child: &ChildRun<'_>,
    function: MirFunctionId,
    timeout: Option<Duration>,
) -> Result<Attempt, String> {
    let mut active = fork_case_child(child, 0, function, timeout)?;
    let ended = wait_for(active.pid, timeout);
    Ok(attempt_from_ended(ended, &mut active.out, &mut active.err))
}

/// Non-Unix hosts lack `fork`-based process isolation for JIT test attempts.
#[cfg(not(unix))]
fn run_in_child(
    _child: &ChildRun<'_>,
    _function: MirFunctionId,
    _timeout: Option<Duration>,
) -> Result<Attempt, String> {
    Err(
        "isolated JIT test execution requires a Unix host (fork is unavailable on this platform)"
            .to_owned(),
    )
}

/// Wait for `pid`, killing it when `timeout` elapses first.
#[cfg(unix)]
fn wait_for(pid: libc::pid_t, timeout: Option<Duration>) -> Ended {
    let deadline = timeout.and_then(|limit| Instant::now().checked_add(limit));
    let mut status = 0;
    let mut pause = Duration::from_micros(100);
    loop {
        let flags = if deadline.is_some() { libc::WNOHANG } else { 0 };
        // SAFETY: `status` is a valid out pointer and `pid` is this process's own child.
        let waited = unsafe { libc::waitpid(pid, &raw mut status, flags) };
        if waited == pid {
            return if libc::WIFSIGNALED(status) {
                Ended::Signaled(libc::WTERMSIG(status))
            } else {
                Ended::Exited(libc::WEXITSTATUS(status))
            };
        }
        if waited < 0 {
            return Ended::Exited(INTERNAL_STATUS);
        }
        if deadline.is_some_and(|limit| Instant::now() >= limit) {
            // SAFETY: `pid` is this process's own child; the wait below reaps it.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
                libc::waitpid(pid, &raw mut status, 0);
            }
            return Ended::TimedOut;
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(5));
    }
}

/// Read a captured stream from its start, split into lines; lossy for non-UTF-8 bytes.
#[cfg(unix)]
fn read_lines(file: &mut File) -> Vec<String> {
    let mut bytes = Vec::new();
    if file.seek(SeekFrom::Start(0)).is_err() || file.read_to_end(&mut bytes).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let mut lines: Vec<String> = text.split('\n').map(str::to_owned).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}
