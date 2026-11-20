//! One Faber trap, one stderr line: the runner and the native clif lane print
//! byte-identical trap text and exit with the same status.
//!
//! The words come from `radix_runtime_contract::trap::text`, shared by both
//! lanes. Programs cover collection checks, arithmetic, checked stores,
//! runtime shape checks and a package-raised trap. The test runs each on the
//! runner (`faber run --device reference`) and as a clif native binary
//! (`faber build -t clif`, which builds the `runtime/clif` archive on first use).
//! It compares all program stderr bytes, removing only the runner's route receipt.
//!
//! Every child runs in its own process group under a hard per-child budget,
//! and the whole executable holds a self-budget just under the stage-4b
//! executor timeout, so a stall fails loudly naming the case and phase
//! instead of dying silently at the executor limit. Each phase start is
//! appended to a progress log under `CARGO_TARGET_TMPDIR` that survives even
//! an external kill of the whole process group.

#![cfg(all(feature = "runner", feature = "mir-clif", feature = "device-runtime"))]

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

const LIST_HEAD: &str =
    "let list<int> xs ← [10, 20, 30]\n    mut int n ← 9\n    let int low ← -1\n";

/// Hard ceiling for one child process. Measured timings sit far below it
/// (runner run well under a second, warm clif build ~1.5 s, cold runtime
/// archive build ~8 s), but a loaded host has been seen to stretch a clif
/// build by minutes when a concurrent cargo pass holds the build-directory
/// lock; the ceiling bounds one pathological child without turning an
/// ordinary loaded delay into a failure.
const CHILD_BUDGET: Duration = Duration::from_secs(300);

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

/// `(name, source, expected trap line)`.
fn cases() -> Vec<(&'static str, String, &'static str)> {
    let list =
        |tail: &str| format!("main {{\n    {LIST_HEAD}    print \"before\"\n    {tail}\n}}\n");
    let text = |tail: &str| {
        format!(
            "main {{\n    let string s ← \"abc\"\n    mut int n ← 9\n    let int low ← -1\n    print \"before\"\n    {tail}\n}}\n"
        )
    };
    vec![
        (
            "integer_zero_divisor",
            "main { mut int zero ← 0\n    print 1 / zero\n}\n".to_owned(),
            "error: numerus division failed",
        ),
        (
            "word_zero_divisor",
            "+++ toml\nlocale = \"la\"\n+++ faber\nincipit { varia modulus<u8> a ← 7\n    varia modulus<u8> b ← 0\n    nota a ÷ b\n}\n".to_owned(),
            "error: modulus division failed",
        ),
        (
            "checked_declaration_store",
            "main { let u8 x ← 200\n    let u8 y ← x * 3 / 2\n    print y\n}\n".to_owned(),
            "error: 300 does not fit in `u8` (declaration of `y`)",
        ),
        (
            "bounded_list_capacity",
            "main {\n    let list<int> raw ← [1, 2, 3]\n    let list<int, size 2> short ← raw ↦ list<int, size 2>\n    print short\n}\n"
                .to_owned(),
            "error: lista to bounded lista conversion failed",
        ),
        (
            "list_window_past_end",
            list("print xs[0‥n]"),
            "error: list range 0‥9 outside 0‥3",
        ),
        (
            "list_window_reversed_interval",
            list("print xs[2‥1]"),
            "error: interval bounds must be monotonic (start ≤ end)",
        ),
        (
            "list_window_negative",
            list("print xs[low‥2]"),
            "error: expected non-negative numerus index",
        ),
        (
            "list_index_past_end",
            list("print xs[n]"),
            "error: array index out of bounds",
        ),
        (
            "list_index_negative",
            list("print xs[low]"),
            "error: expected non-negative numerus index",
        ),
        (
            "text_window_past_end",
            text("print s[0‥n]"),
            "error: text range 0‥9 outside 0‥3",
        ),
        (
            "text_index_past_end",
            text("print s[n]"),
            "error: text index out of bounds",
        ),
        (
            "text_index_negative",
            text("print s[low]"),
            "error: expected non-negative numerus index",
        ),
        (
            "map_missing_key",
            "main {\n    mut map<string, int> m ← empty\n    m.put(\"a\", 1)\n    print \"before\"\n    print m[\"z\"]\n}\n"
                .to_owned(),
            "error: tabula missing key",
        ),
    ]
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

/// Kill the child's whole process group: a grandchild (the runtime archive's
/// cargo, the linker) must not outlive the budget and keep holding shared
/// resources.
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

/// Run `command` to completion under the per-child budget.
///
/// The child gets its own process group, so the budget kill takes its
/// descendants too. Output drains on reader threads, so a chatty child can
/// neither deadlock on a full pipe nor starve the poll loop.
fn run_bounded(command: &mut Command, case: &str, phase: &str, budget: &Budget) -> Output {
    run_bounded_with_limit(command, case, phase, budget, CHILD_BUDGET)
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
/// cargo and linker descendants, not just the `faber` process.
#[cfg(unix)]
fn spawn_in_own_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(not(unix))]
fn spawn_in_own_group(_command: &mut Command) {}

fn run_on_runner(source: &Path, case: &str, budget: &Budget) -> (Option<i32>, Vec<u8>) {
    let output = run_bounded(
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["run", "--device", "reference"])
            .arg(source),
        case,
        "runner run",
        budget,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    let receipt = "engine: runner (explicit reference)\n";
    assert!(
        stderr.starts_with(receipt),
        "{case}: explicit reference route receipt missing: {stderr}"
    );
    (
        output.status.code(),
        output.stderr[receipt.len()..].to_vec(),
    )
}

fn run_on_clif(dir: &Path, name: &str, source: &Path, budget: &Budget) -> (Option<i32>, Vec<u8>) {
    let out_dir = dir.join(format!("{name}-out"));
    let build = run_bounded(
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["build", "-t", "clif", "--out-dir"])
            .arg(&out_dir)
            .arg(source),
        name,
        "clif build",
        budget,
    );
    assert!(
        build.status.success(),
        "{name}: clif build failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let binary = out_dir.join(source.file_stem().expect("source stem"));
    let output = run_bounded(&mut Command::new(&binary), name, "native run", budget);
    (output.status.code(), output.stderr)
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

#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc; run with scripta/toolchain-tests"]
fn the_runner_and_clif_print_the_same_trap_text_and_exit_with_the_same_status() {
    let _ = fs::remove_file(progress_log());
    let budget = Budget::start();
    let dir = tempfile::tempdir().expect("scratch");
    let cases = cases();
    let mut fixtures = cases
        .iter()
        .map(|(name, text, expected)| {
            let source = dir.path().join(format!("{name}.fab"));
            fs::write(&source, text).expect("write source");
            (*name, source, *expected)
        })
        .collect::<Vec<_>>();
    fixtures.push((
        "package_math_shift_overflow",
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/norma/trap-messages/math-shift-overflow"),
        "error: numerus overflow",
    ));

    fixtures.extend([
        (
            "negative_conversion_extent",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/conversio-runtime/negative-size-lift-is-a-named-run-time-error/main.fab",
            ),
            "error: size lift must be non-negative: -3",
        ),
        (
            "negative_shape_scalar",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/slot-lift/a-negative-runtime-size-lift-is-a-named-run-time-error/main.fab",
            ),
            "error: tensor shape scalar is negative",
        ),
        (
            "bounded_byte_conversion",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/bounded-octeti/store-over-the-bound-traps-with-the-carrier-text/main.fab",
            ),
            "error: list<b8> to bounded list<b8> conversion failed",
        ),
        (
            "bounded_text_conversion",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/bounded-textus/store-over-the-bound-traps-with-the-carrier-text/main.fab",
            ),
            "error: textus to bounded textus conversion failed",
        ),
        (
            "negative_shift_count",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/inf/a-negative-shift-count-is-the-run-time-trap/main.fab",
            ),
            "error: negative shift count",
        ),
        (
            "computed_zero_interval_step",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/range-step/computed-zero-step-traps-at-run-time/main.fab",
            ),
            "error: interval step must be positive",
        ),
        (
            "bounded_byte_append_at_capacity",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/bounded-octeti/bounded-octeti-append-at-capacity-fails-at-capacity/main.fab",
            ),
            "error: bounded collection push at capacity",
        ),
        (
            "text_to_numeric_conversion_failure",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/textus-conversio/textus-to-sized-numerus-rejects-non-numeric-text/main.fab",
            ),
            "error: textus to numerus conversion failed",
        ),
        (
            "decimal_division_by_zero",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../corpus/behavior/decimal-faults/d64-division-by-zero-reports-numerus-division-failed/main.fab",
            ),
            "error: numerus division failed",
        ),
    ]);

    assert_eq!(fixtures.len(), 23, "keep the complete trap parity baseline");

    // Fixtures are independent, but unrestricted parallelism would multiply
    // compiler memory use. Three at a time removes the serial subprocess cost
    // while keeping resource use bounded on the test host. Collect all
    // differences before failing so one run reports every pair that diverged.
    let mut differences = Vec::new();
    for batch in fixtures.chunks(3) {
        let budget_ref = &budget;
        let dir_path = dir.path();
        let results = thread::scope(|scope| {
            let jobs = batch
                .iter()
                .map(|(name, source, expected)| {
                    let budget = budget_ref;
                    let dir = dir_path;
                    scope.spawn(move || {
                        budget.check(name, "case");
                        let runner = run_on_runner(source, name, budget);
                        let clif = run_on_clif(dir, name, source, budget);
                        (*name, *expected, runner, clif)
                    })
                })
                .collect::<Vec<_>>();
            jobs.into_iter()
                .map(|job| job.join().expect("trap parity case thread"))
                .collect::<Vec<_>>()
        });
        for (name, expected, runner, clif) in results {
            let expected = (Some(70), format!("{expected}\n").into_bytes());
            if runner != expected {
                differences.push(format!(
                    "{name}: runner produced {runner:?}; expected {expected:?}"
                ));
            }
            if clif != runner {
                differences.push(format!(
                    "{name}: runner produced {runner:?}; clif produced {clif:?}"
                ));
            }
        }
    }
    assert!(
        differences.is_empty(),
        "runner/CLIF trap parity differences:\n{}",
        differences.join("\n")
    );
}
