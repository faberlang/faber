//! One Faber trap, one stderr line: the runner and the native clif lane print
//! byte-identical trap text and exit with the same status.
//!
//! The words come from `radix_runtime_contract::trap::text`, shared by both
//! lanes. Each program here traps through a different collection check; the
//! test runs it on the runner (`faber run --target runner`) and as a clif
//! native binary (`faber build -t clif`, which builds the `runtime/clif`
//! archive on first use) and compares the two.
//!
//! Every child runs in its own process group under a hard per-child budget,
//! and the whole executable holds a self-budget just under the stage-4b
//! executor timeout, so a stall fails loudly naming the case and phase
//! instead of dying silently at the executor limit. Each phase start is
//! appended to a progress log under `CARGO_TARGET_TMPDIR` that survives even
//! an external kill of the whole process group.

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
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

fn first_stderr_line(stderr: &[u8]) -> String {
    String::from_utf8_lossy(stderr)
        .lines()
        .find(|line| !line.starts_with("warning") && !line.starts_with("  "))
        .unwrap_or_default()
        .to_owned()
}

/// Kill the child's whole process group: a grandchild (the runtime archive's
/// cargo, the linker) must not outlive the budget and keep holding shared
/// resources.
#[cfg(unix)]
fn kill_child(child: &mut std::process::Child) -> io::Result<()> {
    // The child called setsid-like process_group(0) at spawn, so its pid is
    // its process group id and the kill takes the cargo/linker descendants.
    unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGKILL) };
    child.wait().map(|_| ())
}

#[cfg(not(unix))]
fn kill_child(child: &mut std::process::Child) -> io::Result<()> {
    child.kill();
    child.wait().map(|_| ())
}

/// Run `command` to completion under the per-child budget.
///
/// The child gets its own process group, so the budget kill takes its
/// descendants too. Output drains on reader threads, so a chatty child can
/// neither deadlock on a full pipe nor starve the poll loop.
fn run_bounded(command: &mut Command, case: &str, phase: &str, budget: &Budget) -> Output {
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
    let stdout_reader = thread::spawn(move || drain(&mut stdout));
    let stderr_reader = thread::spawn(move || drain(&mut stderr));
    // A child never gets more than `CHILD_BUDGET`, and never runs past the
    // shared self-budget: whichever comes first is the kill deadline.
    let deadline = Ord::min(Instant::now() + CHILD_BUDGET, budget.started + TOTAL_BUDGET);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = Output {
                    status,
                    stdout: stdout_reader
                        .join()
                        .expect("stdout reader")
                        .expect("read stdout"),
                    stderr: stderr_reader
                        .join()
                        .expect("stderr reader")
                        .expect("read stderr"),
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
            // Reap the pipes so the reader threads exit before the panic.
            let _ = stdout_reader.join();
            let _ = stderr_reader.join();
            panic!(
                "{case}: {phase} exceeded its {:.0}s budget after {:.1}s and was killed; \
                 later phases are in {}",
                CHILD_BUDGET.as_secs_f64(),
                started.elapsed().as_secs_f64(),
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

fn run_on_runner(source: &Path, case: &str, budget: &Budget) -> (Option<i32>, String) {
    let output = run_bounded(
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["run", "--target", "runner"])
            .arg(source),
        case,
        "runner run",
        budget,
    );
    (output.status.code(), first_stderr_line(&output.stderr))
}

fn run_on_clif(dir: &Path, name: &str, source: &Path, budget: &Budget) -> (Option<i32>, String) {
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
    (output.status.code(), first_stderr_line(&output.stderr))
}

#[test]
fn the_runner_and_clif_print_the_same_trap_text_and_exit_with_the_same_status() {
    let _ = fs::remove_file(progress_log());
    let budget = Budget::start();
    let dir = tempfile::tempdir().expect("scratch");
    let cases = cases();
    let fixtures = cases
        .iter()
        .map(|(name, text, expected)| {
            let source = dir.path().join(format!("{name}.fab"));
            fs::write(&source, text).expect("write source");
            (*name, source, *expected)
        })
        .collect::<Vec<_>>();

    // Fixtures are independent, but unrestricted parallelism would multiply
    // compiler memory use. Three at a time removes the serial subprocess cost
    // while keeping resource use bounded on the test host.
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
            assert_eq!(runner, (Some(70), expected.to_owned()), "{name}: runner");
            assert_eq!(clif, runner, "{name}: clif differs from the runner");
        }
    }
}
