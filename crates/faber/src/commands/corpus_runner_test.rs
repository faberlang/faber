use super::fixture::Fixture;
use super::{
    Case, ChildError, DrainMessage, Expected, Outcome, TargetExpectation, collect_drains,
    judge_pass, parse_case, run_bounded, run_case, runner_lower_args, runner_run_args, single_case,
};
use radix::module::driver::SectionFormat;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn case(args: &[&str]) -> Case {
    Case {
        id: "c".to_owned(),
        category: None,
        domain: None,
        dir: PathBuf::from("/d"),
        input: PathBuf::from("/d/main.fab"),
        args: args.iter().map(|arg| (*arg).to_owned()).collect(),
        stdin: None,
        expect: None,
        target: TargetExpectation {
            outcome: Outcome::Pass,
            phase: None,
            failure_kind: None,
            observed_exit: None,
            args: None,
            diagnostic_contains: None,
            reason: None,
            expect: None,
            timeout_secs: None,
            known_fail_why: None,
            rejects: false,
        },
        timeout: Duration::from_secs(1),
    }
}

#[test]
fn runner_target_pins_the_reference_route() {
    assert_eq!(
        runner_run_args(&case(&[])),
        [
            "run",
            "--target",
            "runner",
            "/d/main.fab",
            "--device",
            "reference"
        ]
    );
    assert_eq!(
        runner_run_args(&case(&["a", "b"])),
        [
            "run",
            "--target",
            "runner",
            "/d/main.fab",
            "--device",
            "reference",
            "--",
            "a",
            "b"
        ]
    );
}

#[cfg(unix)]
#[test]
fn run_bounded_times_out_when_a_descendant_holds_the_pipe_after_the_parent_exits() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pidfile = dir.path().join("pid");
    let mut command = Command::new("sh");
    command
        .args([
            "-c",
            "echo partial; sleep 30 & echo $! > \"$1\"; exit 0",
            "sh",
        ])
        .arg(&pidfile);
    let started = Instant::now();
    let result = run_bounded(&mut command, Stdio::null(), Duration::from_secs(1));
    let elapsed = started.elapsed();
    let Err(ChildError::Timeout(limit, Some(output))) = result else {
        panic!("a descendant holding the pipe must hit the deadline and retain output");
    };
    assert_eq!(limit, Duration::from_secs(1));
    assert!(String::from_utf8_lossy(&output.stdout).contains("partial"));
    assert!(
        elapsed < Duration::from_secs(10),
        "run_bounded took {elapsed:?}"
    );
    let pid = fs::read_to_string(&pidfile)
        .expect("the case recorded its descendant pid")
        .trim()
        .to_owned();
    let alive = || {
        Command::new("sh")
            .args(["-c", "kill -0 \"$1\" 2>/dev/null", "sh", &pid])
            .output()
            .expect("pid probe")
            .status
            .success()
    };
    for _ in 0..40 {
        if !alive() {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("descendant {pid} outlived the process-group kill");
}

#[cfg(unix)]
#[test]
fn run_bounded_returns_output_when_child_and_pipes_close_promptly() {
    let mut command = Command::new("sh");
    command.args(["-c", "echo out; echo err 1>&2"]);
    let Ok(output) = run_bounded(&mut command, Stdio::null(), Duration::from_secs(10)) else {
        panic!("a child whose pipes close promptly must return output");
    };
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("out"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("err"));
}

/// A stand-in `faber` for the runner target: `run` refuses the program for the given
/// reason, and `check --lower` exits with the given code. Every invocation is logged
/// to `calls` so a test can assert which commands the target ran.
#[cfg(unix)]
fn fake_faber(
    dir: &std::path::Path,
    run_stderr: &str,
    lower_exit: i32,
    lower_stderr: &str,
) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("faber");
    let script = format!(
        "#!/bin/sh\necho \"$1 $2\" >> \"{calls}\"\n\
         case \"$1\" in\n\
         run) echo '{run_stderr}' >&2; exit 1;;\n\
         check) echo '{lower_stderr}' >&2; exit {lower_exit};;\n\
         esac\n",
        calls = dir.join("calls").display(),
    );
    fs::write(&path, script).expect("write fake faber");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod fake faber");
    path
}

#[cfg(unix)]
fn library_case(check_only: bool, outcome: Outcome, fragment: Option<&str>) -> Case {
    let mut library = case(&[]);
    library.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: None,
        check_only,
    });
    library.target.outcome = outcome;
    library.target.diagnostic_contains = fragment.map(str::to_owned);
    library.dir = std::env::temp_dir();
    // The synthetic deadline follows the real corpus floor: Case::timeout takes the
    // maximum of this value and CASE_TIMEOUT_SECS = 120. The 1s bound, then the 30s
    // bound, were each breached under the loaded parallel full-suite gate (a31d7dfef0
    // and this recurrence), so library cases use the production floor.
    library.timeout = Duration::from_secs(crate::commands::corpus::CASE_TIMEOUT_SECS);
    library
}

#[cfg(unix)]
fn status(row: &serde_json::Value) -> &str {
    row["status"].as_str().expect("case row has a status")
}

#[cfg(unix)]
fn lower_calls(dir: &std::path::Path) -> usize {
    fs::read_to_string(dir.join("calls"))
        .unwrap_or_default()
        .lines()
        .filter(|line| *line == "check --lower")
        .count()
}

const NO_ENTRY: &str = radix_mir::names::NO_ENTRY_FUNCTION;

#[test]
fn collect_drains_returns_buffered_results_even_when_the_deadline_has_passed() {
    // A parent scheduled late (a saturated machine) must still collect drain results
    // that were already sent; the deadline bounds the wait, not the delivery.
    let (sender, receiver) = std::sync::mpsc::channel();
    sender
        .send(DrainMessage::Data(0, b"out".to_vec()))
        .expect("send stdout");
    sender.send(DrainMessage::Closed(0)).expect("close stdout");
    sender
        .send(DrainMessage::Data(1, b"err".to_vec()))
        .expect("send stderr");
    sender.send(DrainMessage::Closed(1)).expect("close stderr");
    drop(sender);
    let mut parts = [None, None];
    let mut closed = [false, false];
    let passed = collect_drains(
        &receiver,
        &mut parts,
        &mut closed,
        Instant::now() - Duration::from_secs(1),
    );
    assert!(passed);
    assert_eq!(parts[0].as_deref(), Some(&b"out"[..]));
    assert_eq!(parts[1].as_deref(), Some(&b"err"[..]));
}

#[test]
fn runner_lower_standard_checks_then_lowers() {
    assert_eq!(
        runner_lower_args(&case(&[])),
        ["check", "--lower", "/d/main.fab"]
    );
}

#[cfg(unix)]
#[test]
fn a_library_case_that_lowers_passes_without_executing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), NO_ENTRY, 0, "ok");
    let row = run_case(&library_case(true, Outcome::Pass, None), &faber);
    assert_eq!(status(&row), "pass");
    assert_eq!(row["phase"], "lower");
    assert_eq!(lower_calls(dir.path()), 1);
}

#[cfg(unix)]
#[test]
fn a_library_case_that_checks_but_does_not_lower_fails() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), NO_ENTRY, 1, "checks but does not lower");
    let row = run_case(&library_case(true, Outcome::Pass, None), &faber);
    assert_eq!(status(&row), "fail");
}

#[cfg(unix)]
#[test]
fn a_pinned_lowering_defect_is_expected_and_a_lowering_fix_is_a_stale_pin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let broken = fake_faber(dir.path(), NO_ENTRY, 1, "a lowering defect");
    let pinned = library_case(true, Outcome::KnownFail, Some("a lowering defect"));
    assert_eq!(status(&run_case(&pinned, &broken)), "expected-fail");

    let fixed_dir = tempfile::tempdir().expect("tempdir");
    let fixed = fake_faber(fixed_dir.path(), NO_ENTRY, 0, "ok");
    assert_eq!(status(&run_case(&pinned, &fixed)), "fail");
}

#[cfg(unix)]
#[test]
fn a_stale_no_entry_pin_fails_once_the_library_lowers() {
    // The retired pin shape: known-fail on the run refusal. The lower standard
    // judges the case now, so the pin no longer holds and must be removed.
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), NO_ENTRY, 0, "ok");
    let stale = library_case(true, Outcome::KnownFail, Some(NO_ENTRY));
    assert_eq!(status(&run_case(&stale, &faber)), "fail");
}

#[cfg(unix)]
#[test]
fn only_a_check_only_case_with_no_entry_takes_the_lower_standard() {
    // Asserts output: a missing entry function is a real failure.
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), NO_ENTRY, 0, "ok");
    let row = run_case(&library_case(false, Outcome::Pass, None), &faber);
    assert_eq!(status(&row), "fail");
    assert_eq!(lower_calls(dir.path()), 0);

    // Some other refusal: the case fails on its own terms, `check --lower` never runs.
    let other_dir = tempfile::tempdir().expect("tempdir");
    let other = fake_faber(other_dir.path(), "a type error", 0, "ok");
    let row = run_case(&library_case(true, Outcome::Pass, None), &other);
    assert_eq!(status(&row), "fail");
    assert_eq!(lower_calls(other_dir.path()), 0);
}

const PASS_PIN: &str = "\n[targets.runner]\noutcome = \"pass\"\n";

/// A suite-shaped temp tree: `<root>/cases/c/case.toml` beside `main.fab`, returning the pieces
/// `parse_case` takes.
fn suite_case(source: &str, manifest: &str) -> (tempfile::TempDir, PathBuf, PathBuf, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let cases = dir.path().join("cases");
    let case_dir = cases.join("c");
    fs::create_dir_all(&case_dir).expect("case directory");
    fs::write(case_dir.join("main.fab"), source).expect("write source");
    fs::write(case_dir.join("case.toml"), manifest).expect("write manifest");
    (dir, cases, case_dir.join("case.toml"), manifest.to_owned())
}

fn load(source: &str, manifest: &str) -> Result<Case, String> {
    let (_dir, cases, manifest_path, text) = suite_case(source, manifest);
    parse_case(
        &text,
        &manifest_path,
        &cases,
        "runner",
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
}

fn section_text(fixture: Option<&Fixture>) -> Option<&str> {
    match fixture {
        Some(Fixture::Section { bytes, .. }) => std::str::from_utf8(bytes).ok(),
        _ => None,
    }
}

const SECTIONED: &str =
    "main {\n    print \"x\"\n}\n+++ text stdin\nin\n+++ text stdout\nx\n+++ text stderr\nerr\n";

#[test]
fn a_section_only_case_is_a_valid_pass_case() {
    let manifest = format!("version = 1\ninput = \"main.fab\"\n{PASS_PIN}");
    let case = load(SECTIONED, &manifest).expect("sections supply the oracle");
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(section_text(expect.stdout.as_ref()), Some("x\n"));
    assert_eq!(section_text(expect.stderr.as_ref()), Some("err\n"));
    assert_eq!(section_text(case.stdin.as_ref()), Some("in\n"));

    let only_stdout = "main {\n}\n+++ text stdout\n\n";
    let case = load(only_stdout, &manifest).expect("one stream is enough");
    assert!(case.expect.is_some_and(|item| item.stdout.is_some()));
    assert!(case.stdin.is_none());
}

#[test]
fn a_pass_case_without_sections_or_assertions_still_needs_an_oracle() {
    let manifest = format!("version = 1\ninput = \"main.fab\"\n{PASS_PIN}");
    let error = load("main {\n}\n", &manifest)
        .err()
        .expect("no oracle anywhere");
    assert!(error.contains("check_only"), "{error}");
}

#[test]
fn a_stream_in_a_section_and_in_the_manifest_is_an_error_naming_both_places() {
    let cases = [
        (
            "version = 1\ninput = \"main.fab\"\nstdin = \"in.txt\"\n",
            "stdin",
            "in.txt",
        ),
        (
            "version = 1\ninput = \"main.fab\"\n[expect]\nstdout = \"out.expected\"\n",
            "stdout",
            "out.expected",
        ),
        (
            "version = 1\ninput = \"main.fab\"\n[expect]\nstderr = \"err.expected\"\n",
            "stderr",
            "err.expected",
        ),
    ];
    for (head, stream, file) in cases {
        let manifest = format!("{head}{PASS_PIN}");
        let error = load(SECTIONED, &manifest)
            .err()
            .expect("two places are refused");
        assert!(error.contains(&format!("+++ text {stream}")), "{error}");
        assert!(error.contains(file), "{error}");
        assert!(
            error.contains(&format!("{stream} is given in two places")),
            "{error}"
        );
    }

    // A per-target pin counts as a place just like the base table.
    let pinned = "version = 1\ninput = \"main.fab\"\n[targets.runner]\noutcome = \"pass\"\n[targets.runner.expect]\nstdout = \"t.expected\"\n";
    let error = load(SECTIONED, pinned).err().expect("target pin conflicts");
    assert!(
        error.contains("+++ text stdout") && error.contains("t.expected"),
        "{error}"
    );
}

#[test]
fn a_section_layout_error_in_the_input_is_a_load_error_naming_the_file() {
    let duplicate = "main {\n}\n+++ text stdout\na\n+++ text stdout\nb\n";
    let manifest = format!("version = 1\ninput = \"main.fab\"\n{PASS_PIN}");
    let error = load(duplicate, &manifest).err().expect("duplicate section");
    assert!(error.contains("main.fab"), "{error}");
}

fn bare_input(source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let input = dir.path().join("main.fab");
    fs::write(&input, source).expect("write source");
    (dir, input)
}

fn single(input: &Path, explicit: Option<&Path>) -> Result<Case, String> {
    single_case(input, explicit).map_err(|error| error.message)
}

#[test]
fn a_bare_input_with_a_stdout_section_uses_it_and_needs_no_sidecar() {
    let (_dir, input) = bare_input(SECTIONED);
    let case = single(&input, None).expect("section is the oracle");
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(section_text(expect.stdout.as_ref()), Some("x\n"));
    assert_eq!(section_text(expect.stderr.as_ref()), Some("err\n"));
    assert_eq!(section_text(case.stdin.as_ref()), Some("in\n"));
}

#[test]
fn a_bare_input_without_sections_keeps_the_default_sidecar_even_when_missing() {
    let (_dir, input) = bare_input("main {\n}\n");
    let case = single(&input, None).expect("missing sidecar is not a load error");
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(
        expect.stdout,
        Some(Fixture::File(input.with_extension("expected")))
    );
}

#[test]
fn a_stdout_section_and_a_sidecar_or_explicit_golden_are_two_places() {
    let (dir, input) = bare_input(SECTIONED);
    fs::write(input.with_extension("expected"), "x\n").expect("write sidecar");
    let error = single(&input, None).err().expect("sidecar conflicts");
    assert!(
        error.contains("+++ text stdout") && error.contains("main.expected"),
        "{error}"
    );

    let explicit = dir.path().join("other.golden");
    let error = single(&input, Some(&explicit))
        .err()
        .expect("explicit golden conflicts");
    assert!(
        error.contains("+++ text stdout") && error.contains("other.golden"),
        "{error}"
    );
    assert!(error.contains("--expected"), "{error}");
}

#[test]
fn a_sidecar_beside_a_stdin_or_stderr_only_section_file_is_not_a_conflict() {
    let (_dir, input) = bare_input("main {\n}\n+++ text stdin\nin\n");
    fs::write(input.with_extension("expected"), "x\n").expect("write sidecar");
    let case = single(&input, None).expect("stdin section does not claim stdout");
    assert_eq!(section_text(case.stdin.as_ref()), Some("in\n"));
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(
        expect.stdout,
        Some(Fixture::File(input.with_extension("expected")))
    );
}

#[cfg(unix)]
#[test]
fn section_goldens_are_judged_under_the_section_whitespace_rule() {
    use std::os::unix::process::ExitStatusExt;
    let mut pinned = case(&[]);
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::Section {
            origin: "c.fab: +++ text stdout".to_owned(),
            format: SectionFormat::Text,
            bytes: b"total 42  \n\n".to_vec(),
        }),
        stderr: Some(Fixture::Section {
            origin: "c.fab: +++ text stderr".to_owned(),
            format: SectionFormat::Text,
            bytes: b"\nwarn".to_vec(),
        }),
        stdout_contains: None,
        stderr_contains: None,
        check_only: false,
    });
    let run = |stdout: &str, stderr: &str| {
        let output = std::process::Output {
            status: std::process::ExitStatus::from_raw(0),
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
        };
        let expected = pinned.expect.as_ref().expect("oracle");
        let stdout = expected.stdout.as_ref().map(Fixture::read).transpose();
        let stderr = expected.stderr.as_ref().map(Fixture::read).transpose();
        judge_pass(
            &pinned,
            stdout.expect("section").as_ref(),
            stderr.expect("section").as_ref(),
            &output,
        )
    };
    assert_eq!(run("total 42\r\n", "warn\n").0, "pass");
    assert_eq!(
        run("  total 42\n", "warn\n"),
        ("fail", Some("stdout mismatch".to_owned()))
    );
    assert_eq!(
        run("total 42\n", "warn\n\nmore\n"),
        ("fail", Some("stderr mismatch".to_owned()))
    );
}
