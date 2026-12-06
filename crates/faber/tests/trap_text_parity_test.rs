//! One Faber trap, one stderr line: the runner and the native clif lane print
//! byte-identical trap text and exit with the same status.
//!
//! The words come from `radix_runtime_contract::trap::text` and the corpus
//! pins. The comparison covers a checked list store and integer division
//! on the runner (`faber run --device interpreter`) and in a clif
//! native binary (`faber build --target clif`). It compares program stderr
//! byte for byte, removing only the runner's engine receipt.
//!
//! Every child runs in its own process group under a hard per-child budget,
//! and the whole executable holds a self-budget just under the stage-4b
//! executor timeout, so a stall fails loudly naming the case and phase
//! instead of dying silently at the executor limit. Each phase start is
//! appended to a progress log under `CARGO_TARGET_TMPDIR` that survives even
//! an external kill of the whole process group.

#![cfg(all(feature = "run", feature = "mir-clif", feature = "device-runtime"))]

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

/// Self-budget for the whole executable, kept under the stage-4b executor
/// timeout (600 s) with room for the kill grace: past it the test fails
/// itself, naming the case and phase, rather than being killed unnamed.
const TOTAL_BUDGET: Duration = Duration::from_secs(540);

/// Poll interval while a child runs.
const POLL: Duration = Duration::from_millis(50);

/// Grace period for output readers to observe EOF after their process group
/// has been killed.
const READER_KILL_GRACE: Duration = Duration::from_secs(1);

/// Wall-clock budget shared by every phase of this executable.
struct Budget {
    started: Instant,
    deadline: Instant,
}

impl Budget {
    fn start() -> Budget {
        Budget {
            started: Instant::now(),
            deadline: Instant::now() + TOTAL_BUDGET,
        }
    }

    fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Panic once the self-budget is gone: the executor would kill the
    /// executable unnamed shortly anyway.
    fn check(&self, case: &str, phase: &str) {
        if Instant::now() >= self.deadline {
            panic!(
                "{case}: {phase} cannot start at +{:.0}s: the {:.0}s self-budget is spent",
                self.elapsed().as_secs_f64(),
                TOTAL_BUDGET.as_secs_f64(),
            );
        }
    }
}

/// The phase log, one line per phase start, truncated at test start.
///
/// Captured test output dies with the process when an executor kills the
/// whole group; this file does not, so the log names the phase a stall
/// reached even then.
fn progress_log() -> PathBuf {
    let base =
        std::env::var_os("CARGO_TARGET_TMPDIR").map_or_else(std::env::temp_dir, PathBuf::from);
    base.join("trap_text_parity_progress.log")
}

fn note(budget: &Budget, case: &str, phase: &str) {
    let line = format!(
        "[{:8.1}s] {case}: {phase}\n",
        budget.elapsed().as_secs_f64()
    );
    // Lost with a killed process, but shown by the harness on any failure.
    eprint!("{line}");
    let _ = fs::create_dir_all(progress_log().parent().unwrap_or_else(|| Path::new(".")));
    let _ = OpenOptions::new()
        .create(true)
        .append(true)
        .open(progress_log())
        .and_then(|mut log| log.write_all(line.as_bytes()));
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    // The child called setsid-like process_group(0) at spawn, so its pid is
    // its process group id. This is also useful after the direct child exits:
    // descendants may still own its output pipes.
    unsafe { libc::killpg(pid as libc::pid_t, libc::SIGKILL) };
}

#[cfg(not(unix))]
fn kill_process_group(_pid: u32) {}

/// Kill the child's whole process group: a grandchild (the system linker)
/// must not outlive the budget and keep holding shared resources.
#[cfg(unix)]
fn kill_child(child: &mut std::process::Child) -> io::Result<()> {
    kill_process_group(child.id());
    child.wait().map(|_| ())
}

#[cfg(not(unix))]
fn kill_child(child: &mut std::process::Child) -> io::Result<()> {
    child.kill();
    child.wait().map(|_| ())
}

/// A reader result that could not be collected before its deadline.
enum ReaderWaitError {
    Deadline,
    Disconnected,
    Read(io::Error),
}

fn collect_reader(
    reader: &Receiver<io::Result<Vec<u8>>>,
    deadline: Instant,
) -> Result<Vec<u8>, ReaderWaitError> {
    match reader.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(error)) => Err(ReaderWaitError::Read(error)),
        Err(RecvTimeoutError::Timeout) => Err(ReaderWaitError::Deadline),
        Err(RecvTimeoutError::Disconnected) => Err(ReaderWaitError::Disconnected),
    }
}

/// Give both readers a bounded opportunity to finish after a process-group
/// kill. Receivers are intentionally used instead of joining reader threads:
/// a descendant can keep a pipe open even after its direct child has exited.
fn drain_readers_briefly(
    stdout: &Receiver<io::Result<Vec<u8>>>,
    stderr: &Receiver<io::Result<Vec<u8>>>,
    deadline: Instant,
) {
    let _ = stdout.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    let _ = stderr.recv_timeout(deadline.saturating_duration_since(Instant::now()));
}

fn reader_wait_description(error: ReaderWaitError) -> String {
    match error {
        ReaderWaitError::Deadline => "did not finish before the deadline".to_owned(),
        ReaderWaitError::Disconnected => "stopped without returning output".to_owned(),
        ReaderWaitError::Read(error) => format!("failed while reading output: {error}"),
    }
}

fn run_bounded_with_limit(
    command: &mut Command,
    case: &str,
    phase: &str,
    budget: &Budget,
    child_budget: Duration,
) -> Output {
    budget.check(case, phase);
    let started = Instant::now();
    note(budget, case, &format!("{phase}: start"));
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    spawn_in_own_group(command);
    let mut child = command
        .spawn()
        .unwrap_or_else(|error| panic!("{case}: {phase}: spawn failed: {error}"));
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let drain = |pipe: &mut dyn Read| -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        pipe.read_to_end(&mut bytes)?;
        Ok(bytes)
    };
    let (stdout_sender, stdout_reader) = mpsc::channel();
    let (stderr_sender, stderr_reader) = mpsc::channel();
    thread::spawn(move || {
        let _ = stdout_sender.send(drain(&mut stdout));
    });
    thread::spawn(move || {
        let _ = stderr_sender.send(drain(&mut stderr));
    });
    // A child never gets more than `child_budget`, and never runs past the
    // shared self-budget: whichever comes first is the kill deadline.
    let deadline = Ord::min(Instant::now() + child_budget, budget.started + TOTAL_BUDGET);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = collect_reader(&stdout_reader, deadline);
                let stderr = collect_reader(&stderr_reader, deadline);
                let (stdout, stderr) = match (stdout, stderr) {
                    (Ok(stdout), Ok(stderr)) => (stdout, stderr),
                    (stdout, stderr) => {
                        kill_process_group(child.id());
                        drain_readers_briefly(
                            &stdout_reader,
                            &stderr_reader,
                            Instant::now() + READER_KILL_GRACE,
                        );
                        let reason = stdout
                            .err()
                            .or_else(|| stderr.err())
                            .expect("at least one reader failed");
                        panic!(
                            "{case}: {phase}: output reader {} after its {:.0}s child budget; \
                             killed the process group because a descendant may still hold an output pipe",
                            reader_wait_description(reason),
                            child_budget.as_secs_f64(),
                        );
                    }
                };
                let output = Output {
                    status,
                    stdout,
                    stderr,
                };
                note(
                    budget,
                    case,
                    &format!(
                        "{phase}: done, status {status}, {:.1}s",
                        started.elapsed().as_secs_f64()
                    ),
                );
                return output;
            }
            Ok(None) => {}
            Err(error) => panic!("{case}: {phase}: wait failed: {error}"),
        }
        if Instant::now() >= deadline {
            kill_child(&mut child).expect("kill timed-out child");
            // Reap the pipes only for a bounded grace period. A descendant
            // outside the process group must not keep this test blocked.
            drain_readers_briefly(
                &stdout_reader,
                &stderr_reader,
                Instant::now() + READER_KILL_GRACE,
            );
            panic!(
                "{case}: {phase} exceeded its {:.0}s budget after {:.1}s and was killed; \
                 output readers were given a {:.0}s grace period because a descendant may hold a pipe; \
                 later phases are in {}",
                child_budget.as_secs_f64(),
                started.elapsed().as_secs_f64(),
                READER_KILL_GRACE.as_secs_f64(),
                progress_log().display(),
            );
        }
        thread::sleep(POLL);
    }
}

/// Put the child in its own process group so the budget kill reaches the
/// linker descendants, not just the `faber` process.
#[cfg(unix)]
fn spawn_in_own_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(not(unix))]
fn spawn_in_own_group(_command: &mut Command) {}

#[test]
#[ignore = "toolchain test: spawns faber and the native linker; run with scripta/toolchain-tests"]
fn the_runner_and_clif_print_the_same_trap_text_and_exit_with_the_same_status() {
    let budget = Budget::start();
    let _ = fs::remove_file(progress_log());
    let dir = tempfile::tempdir().expect("trap parity scratch directory");
    let faber = env!("CARGO_BIN_EXE_faber");
    let cases: [(&str, &str, &[u8], &[u8]); 2] = [
        (
            "checked_store",
            include_str!(
                "../../../corpus/behavior/k11/k11-list-index-form-out-of-range-is-fatal-with-the-read-trap/main.fab"
            ),
            b"",
            b"error: array index out of bounds\n",
        ),
        (
            "division_by_zero",
            include_str!(
                "../../../corpus/behavior/exact-integer/integer-division-by-zero-is-a-named-failure/main.fab"
            ),
            b"a\n",
            b"error: integer division failed\n",
        ),
    ];
    for (case, source, stdout, stderr) in cases {
        let path = dir.path().join(format!("{case}.fab"));
        fs::write(&path, source).expect("write corpus source");
        let built = run_bounded_with_limit(
            Command::new(faber)
                .args(["build", "--target", "clif", "--out-dir"])
                .arg(dir.path())
                .arg(&path),
            case,
            "native build",
            &budget,
            Duration::from_secs(120),
        );
        assert!(built.status.success(), "{case}: native build: {built:?}");
        let native = run_bounded_with_limit(
            &mut Command::new(dir.path().join(case)),
            case,
            "native run",
            &budget,
            Duration::from_secs(20),
        );
        let runner = run_bounded_with_limit(
            Command::new(faber)
                .args(["run", "--device", "interpreter"])
                .arg(path),
            case,
            "interpreter run",
            &budget,
            Duration::from_secs(20),
        );
        assert_eq!(native.status.code(), Some(70), "{case}: {native:?}");
        assert_eq!(
            runner.status.code(),
            native.status.code(),
            "{case}: {runner:?}"
        );
        assert_eq!(native.stdout, stdout, "{case}: native stdout");
        assert_eq!(runner.stdout, stdout, "{case}: interpreter stdout");
        assert_eq!(native.stderr, stderr, "{case}: native stderr: {native:?}");
        assert_eq!(
            runner.stderr.strip_prefix(b"engine: interpreter\n"),
            Some(native.stderr.as_slice()),
            "{case}: interpreter stderr: {runner:?}"
        );
    }
}

#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn reader_wait_is_bounded_when_a_descendant_holds_the_output_pipe() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let budget = Budget::start();
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| {
        run_bounded_with_limit(
            Command::new("sh").args(["-c", "sleep 10 & exit 0"]),
            "pipe_holder",
            "reader regression",
            &budget,
            Duration::from_secs(2),
        )
    }));

    let message = match result {
        Ok(_) => panic!("a descendant holding the output pipe should exceed the reader deadline"),
        Err(payload) => payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| {
                payload
                    .downcast_ref::<&str>()
                    .map(|message| (*message).to_owned())
            })
            .expect("reader timeout panic message"),
    };
    assert!(message.contains("output reader"), "{message}");
    assert!(
        message.contains("descendant may still hold an output pipe"),
        "{message}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "reader wait exceeded its bound: {:.2}s",
        started.elapsed().as_secs_f64(),
    );
}
