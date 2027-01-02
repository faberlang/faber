#![cfg(feature = "private-tests")]
use super::fixture::Fixture;
use super::{
    Case, ChildError, DrainMessage, Expected, Outcome, TargetExpectation, collect_drains,
    judge_case_output, judge_pass, library_probe_run_args, parse_case, parse_source_case,
    run_bounded, run_case, runner_lower_args, runner_run_args, runner_run_args_for_threads,
    runner_run_args_with_output_dir, single_case, thread_outputs_disagree,
};
use std::collections::BTreeMap;
use std::fs;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn case(args: &[&str]) -> Case {
    Case {
        needs_device_only: false,
        implicit_library: false,
        id: "c".to_owned(),
        category: None,
        domain: None,
        dir: PathBuf::from("/d"),
        input: PathBuf::from("/d/main.fab"),
        args: args.iter().map(|arg| (*arg).to_owned()).collect(),
        file_oracles: Vec::new(),
        stdin: None,
        expect: None,
        target: TargetExpectation {
            outcome: Outcome::Pass,
            group_declared_noop: false,
            phase: None,
            args: None,
            device_mode: None,
            engine: None,
            threads: None,
            reason: None,
            timeout_secs: None,
            accepts: false,
            rejects: false,
            reject_tokens: Vec::new(),
            expect: None,
        },
        timeout: Duration::from_secs(1),
        has_tests: false,
        test_only: false,
    }
}

#[cfg(unix)]
fn expected_exit_case(exit: i32, exit_nonzero: bool) -> Case {
    let mut case = case(&[]);
    case.expect = Some(Expected {
        exit,
        exit_nonzero,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    case
}

#[cfg(unix)]
fn output_with_raw_status(raw_status: i32) -> Output {
    Output {
        status: ExitStatus::from_raw(raw_status),
        stdout: Vec::new(),
        stderr: Vec::new(),
    }
}

#[cfg(unix)]
#[test]
fn corpus_known_stderr_mismatch_pin_requires_the_missing_warning_output() {
    let mut pinned = case(&[]);
    pinned.target.outcome = Outcome::Rejects;
    pinned.target.phase = Some("run".to_owned());
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: Some(Fixture::text("skipped: forty\n")),
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let no_warning = Output {
        status: ExitStatus::from_raw(0),
        stdout: Vec::new(),
        stderr: Vec::new(),
    };
    assert_eq!(
        judge_case_output(&pinned, None, &no_warning),
        ("fail", Some("stderr mismatch".to_owned()), None)
    );

    let warning_present = Output {
        status: ExitStatus::from_raw(0),
        stdout: Vec::new(),
        stderr: b"skipped: forty\n".to_vec(),
    };
    assert_eq!(
        judge_case_output(&pinned, None, &warning_present),
        ("pass", None, None)
    );
}

#[cfg(unix)]
#[test]
fn corpus_stderr_contains_list_requires_every_fragment() {
    let mut pinned = case(&[]);
    pinned.target.outcome = Outcome::Rejects;
    pinned.target.phase = Some("run".to_owned());
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec![
            "E_DEVICE_UNSUPPORTED".to_owned(),
            "collection op TensorFlatten has no kernel plan".to_owned(),
        ],
        check_only: false,
    });
    let output = |stderr: &str| Output {
        status: ExitStatus::from_raw(0),
        stdout: Vec::new(),
        stderr: stderr.as_bytes().to_vec(),
    };
    assert_eq!(
        judge_case_output(
            &pinned,
            None,
            &output("collection op TensorFlatten has no kernel plan\n")
        ),
        ("fail", Some("stderr diagnostic mismatch".to_owned()), None)
    );
    assert_eq!(
        judge_case_output(
            &pinned,
            None,
            &output("E_DEVICE_UNSUPPORTED\ncollection op TensorFlatten has no kernel plan\n"),
        ),
        ("pass", None, None)
    );
}

#[cfg(unix)]
#[test]
fn corpus_nonzero_exit_rule_accepts_a_nonzero_code() {
    let case = expected_exit_case(0, true);

    assert_eq!(
        judge_pass(&case, None, None, &output_with_raw_status(7 << 8)),
        ("pass", None)
    );
}

#[cfg(unix)]
#[test]
fn corpus_trap_case_judges_stderr_by_fragment_not_its_reference_wording() {
    // A trap case declares `exit_nonzero` and a `text stderr` section that documents the
    // reference wording. The run's own stderr may carry a compile warning ahead of the trap, so
    // the declared fragment is what judges it; the section is not compared byte for byte.
    let mut case = expected_exit_case(0, true);
    let expected = case.expect.as_mut().expect("expectation");
    expected.stderr = Some(Fixture::text(
        "error: 300 does not fit in `u8` (declaration of `s`)\n",
    ));
    expected.stderr_contains = vec!["does not fit in `u8` (declaration of `s`)".to_owned()];
    let golden = expected.stderr.as_ref().map(Fixture::read);
    let trapped = Output {
        status: ExitStatus::from_raw(70 << 8),
        stdout: Vec::new(),
        stderr: b"warning[WARN041:io_form_deprecated]: `nota` is deprecated\nerror: 300 does not fit in `u8` (declaration of `s`)\n".to_vec(),
    };
    assert_eq!(
        judge_pass(&case, None, golden.as_ref(), &trapped),
        ("pass", None)
    );

    // The same stderr drift still fails a clean-exit case: there stderr is the program's own
    // output, which every target must reproduce byte for byte.
    let mut clean = expected_exit_case(0, false);
    clean.expect.as_mut().expect("expectation").stderr = Some(Fixture::text(
        "error: 300 does not fit in `u8` (declaration of `s`)\n",
    ));
    let clean_golden = clean
        .expect
        .as_ref()
        .and_then(|expected| expected.stderr.as_ref())
        .map(Fixture::read);
    let clean_output = Output {
        status: ExitStatus::from_raw(0),
        stdout: Vec::new(),
        stderr: b"warning[WARN041:io_form_deprecated]: `nota` is deprecated\nerror: 300 does not fit in `u8` (declaration of `s`)\n".to_vec(),
    };
    assert_eq!(
        judge_pass(&clean, None, clean_golden.as_ref(), &clean_output),
        ("fail", Some("stderr mismatch".to_owned()))
    );
}

#[cfg(unix)]
#[test]
fn corpus_exact_exit_mismatch_renders_signal_number() {
    let case = expected_exit_case(4, false);

    let (status, reason) = judge_pass(&case, None, None, &output_with_raw_status(11));
    assert_eq!(status, "fail");
    assert_eq!(
        reason.as_deref(),
        Some("exit mismatch: expected exit code 4, got signal 11")
    );
}

#[cfg(unix)]
#[test]
fn corpus_identical_exit_code_never_yields_a_mismatch_reason() {
    let case = expected_exit_case(0, false);

    assert_eq!(
        judge_pass(&case, None, None, &output_with_raw_status(0)),
        ("pass", None)
    );
}

#[cfg(unix)]
#[test]
fn runner_cpu_thread_sweep_passes_device_and_each_count_and_names_divergence() {
    let dir = tempfile::tempdir().expect("case directory");
    let input = dir.path().join("main.fab");
    fs::write(&input, "main {}\n").expect("write case input");
    let faber = dir.path().join("fake-faber");
    fs::write(
        &faber,
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$PWD/argv\"\nprintf '%s\\n' \"$5\"\n",
    )
    .expect("write runner stand-in");
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(&faber, fs::Permissions::from_mode(0o755)).expect("make executable");
    let mut test_case = case(&[]);
    test_case.dir = dir.path().to_path_buf();
    test_case.input = input;
    test_case.target.threads = Some(vec![1, 2]);
    test_case.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("1\n")),
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });

    let row = run_case(&test_case, &faber);
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["thread_counts"], serde_json::json!([1, 2]));
    assert_eq!(row["thread_count"], 2);
    assert!(
        row["reason"].as_str().unwrap().contains("thread count 2"),
        "{row}"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("argv")).expect("captured args"),
        format!(
            "run\n--device\ncpu\n--threads\n2\n{}\n",
            test_case.input.display()
        )
    );
}

#[cfg(unix)]
#[test]
fn runner_thread_output_comparison_checks_status_and_exact_stream_bytes() {
    let output = |status, stdout: &[u8]| Output {
        status: ExitStatus::from_raw(status << 8),
        stdout: stdout.to_vec(),
        stderr: Vec::new(),
    };
    let baseline = output(0, b"ok\n");
    let mut runner = output(0, b"ok\n");
    runner.stderr = b"engine: cpu\nkernels: 1\nwarning\n".to_vec();
    let mut emitted = output(0, b"ok\n");
    emitted.stderr = b"warning\n".to_vec();
    assert!(!thread_outputs_disagree(&runner, &emitted));
    assert!(thread_outputs_disagree(&baseline, &output(0, b"bad\n")));
    assert!(thread_outputs_disagree(&baseline, &output(1, b"ok\n")));
}

#[test]
fn case_target_cpu_engine_defaults_to_the_standard_thread_sweep() {
    let cases = tempfile::tempdir().expect("cases");
    let file = cases.path().join("cpu.fab");
    fs::write(
        &file,
        "+++ toml\n[case.targets.interpreter]\nengine = 'cpu'\n+++ faber\nmain {}\n",
    )
    .expect("write CPU case");
    let case = parse_source_case(&file, cases.path(), "interpreter", &BTreeMap::new())
        .expect("CPU target pin");
    assert_eq!(case.target.threads, Some(vec![1, 2, 3, 7, 8]));
}

#[test]
fn runner_cpu_thread_args_select_cpu_device_and_threads() {
    let mut configured = case(&[]);
    configured.target.threads = Some(vec![1, 2, 3, 7, 8]);
    assert_eq!(
        runner_run_args_for_threads(&configured, None, Some(7)),
        ["run", "--device", "cpu", "--threads", "7", "/d/main.fab"]
    );
}

#[test]
fn runner_passes_output_paths_from_fresh_file_oracle_directory_as_case_args() {
    let mut case = case(&["{file:output.pnm}"]);
    case.file_oracles = vec![super::FileOracle {
        path: PathBuf::from("output.pnm"),
        sha256: handroll::sha256_hex(b"pnm"),
    }];
    let output = tempfile::tempdir().expect("fresh output directory");

    let args = runner_run_args_with_output_dir(&case, Some(output.path()));
    assert_eq!(
        args.last().map(String::as_str),
        Some(
            output
                .path()
                .join("output.pnm")
                .to_str()
                .expect("UTF-8 test path")
        )
    );
    assert!(
        args.last()
            .expect("output argument")
            .starts_with(output.path().to_str().expect("UTF-8 test path"))
    );
}

#[test]
fn runner_target_passes_explicit_device_mode_only_when_configured() {
    let source = "main { print 1 }\n+++ text stdout\n1\n";
    let manifest =
        "version = 1\ninput = \"main.fab\"\n[targets.interpreter]\ndevice_mode = \"eligible\"\n";
    let configured = load(source, manifest).expect("runner device mode is valid");
    assert_eq!(
        configured.target.device_mode,
        Some(faber_cli_core::cli::DeviceMode::Eligible)
    );
    assert_eq!(
        runner_run_args(&configured),
        [
            "run",
            "--device",
            "interpreter",
            "--device-mode",
            "eligible",
            configured.input.to_str().expect("UTF-8 test path")
        ]
    );
    assert_eq!(
        runner_lower_args(&configured),
        [
            "check",
            "--lower",
            "--target",
            "interpreter",
            "--device-mode",
            "eligible",
            configured.input.to_str().expect("UTF-8 test path")
        ]
    );
}

#[test]
fn runner_target_pins_the_reference_route() {
    assert_eq!(
        runner_run_args(&case(&[])),
        ["run", "--device", "interpreter", "/d/main.fab"]
    );
    assert_eq!(
        runner_run_args(&case(&["a", "b"])),
        [
            "run",
            "--device",
            "interpreter",
            "/d/main.fab",
            "--",
            "a",
            "b"
        ]
    );
}

#[test]
fn library_probe_run_args_falls_back_when_interpreter_is_absent() {
    let args = library_probe_run_args(&case(&[]));
    assert_eq!(args, ["run", "/d/main.fab"]);
}

#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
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
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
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
fn library_case(check_only: bool, _outcome: Outcome, _fragment: Option<&str>) -> Case {
    let mut library = case(&[]);
    library.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only,
    });
    library.dir = std::env::temp_dir();
    // The synthetic deadline follows the real corpus floor: Case::timeout takes the
    // maximum of this value and CASE_TIMEOUT_SECS = 120. The 1s bound, then the 30s
    // bound, were each breached under the loaded parallel full-suite gate (a31d7dfef0
    // and this recurrence), so library cases use the production floor.
    library.timeout = Duration::from_secs(crate::CASE_TIMEOUT_SECS);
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
        ["check", "--lower", "--target", "interpreter", "/d/main.fab"]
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
fn a_lowering_defect_fails_and_a_lowering_fix_passes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let broken = fake_faber(dir.path(), NO_ENTRY, 1, "a lowering defect");
    let pinned = library_case(true, Outcome::Rejects, Some("a lowering defect"));
    assert_eq!(status(&run_case(&pinned, &broken)), "fail");

    let fixed_dir = tempfile::tempdir().expect("tempdir");
    let fixed = fake_faber(fixed_dir.path(), NO_ENTRY, 0, "ok");
    assert_eq!(status(&run_case(&pinned, &fixed)), "pass");
}

#[cfg(unix)]
#[test]
fn a_library_with_no_entry_passes_once_it_lowers() {
    // The retired pin shape: known-fail on the run refusal. The lower standard
    // judges the case now, so the pin no longer holds and must be removed.
    let dir = tempfile::tempdir().expect("tempdir");
    let faber = fake_faber(dir.path(), NO_ENTRY, 0, "ok");
    let stale = library_case(true, Outcome::Rejects, Some(NO_ENTRY));
    assert_eq!(status(&run_case(&stale, &faber)), "pass");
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

const PASS_PIN: &str = "\n[targets.interpreter]\n";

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
        "interpreter",
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
}

fn section_text(fixture: Option<&Fixture>) -> Option<&str> {
    fixture.and_then(|item| std::str::from_utf8(&item.bytes).ok())
}

const SECTIONED: &str =
    "main {\n    print \"x\"\n}\n+++ text stdin\nin\n+++ text stdout\nx\n+++ text stderr\nerr\n";

#[test]
fn corpus_device_suite_loads_with_flat_manifests() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device");
    let loaded = super::load_suite(&suite, "clif-jit")
        .unwrap_or_else(|error| panic!("device suite: {error}"));
    let case = loaded
        .cases
        .iter()
        .find(|case| case.id == "c4-gemv-transposed-slab")
        .expect("transposed slab case is registered");
    let expect = case.expect.as_ref().expect("stdout oracle");
    assert_eq!(section_text(expect.stdout.as_ref()), Some("-9.0\n0\n"));
}

#[test]
fn corpus_device_manifest_rejects_nested_locale_table() {
    let nested = "[locale]\nlocale = \"en\"\nversion = 1\ninput = \".\"\n";
    let error = load(SECTIONED, nested)
        .err()
        .expect("nested locale is invalid");
    assert!(error.contains("locale"), "{error}");

    let flat = "version = 1\ninput = \".\"\n";
    let (_dir, cases, path, text) = suite_case(SECTIONED, flat);
    let src = path.parent().unwrap().join("src");
    fs::create_dir_all(&src).expect("src directory");
    fs::write(src.join("main.fab"), SECTIONED).expect("package source");
    parse_case(
        &text,
        &path,
        &cases,
        "clif-jit",
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
    .expect("flat manifest loads");
}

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
fn run_stderr_oracles_ignore_route_report_lines_but_keep_program_output() {
    let stderr = b"engine: interpreter\ndevice: selected backend `cpu` on host (memory budget 900 bytes)\nkernels: cpu, 4 workers, 1 partitions\nwarn\n";
    assert_eq!(
        super::without_engine_route_lines(stderr),
        b"warn\n",
        "the harness ignores only routing summaries"
    );
}

#[test]
fn a_stderr_only_case_leaves_stdout_unchecked() {
    let manifest = format!("version = 1\ninput = \"main.fab\"\n{PASS_PIN}");
    let case = load("main {\n}\n+++ text stderr\n\n", &manifest).expect("stderr is the oracle");
    let expect = case.expect.as_ref().expect("oracle");
    assert!(expect.stdout.is_none(), "no stdout section: not compared");
    assert!(expect.stderr.is_some());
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
fn a_file_path_key_in_a_manifest_is_refused_naming_the_key() {
    let cases = [
        (
            "version = 1\ninput = \"main.fab\"\nstdin = \"in.txt\"\n",
            "stdin",
        ),
        (
            "version = 1\ninput = \"main.fab\"\n[expect]\nstdout = \"out.expected\"\n",
            "stdout",
        ),
        (
            "version = 1\ninput = \"main.fab\"\n[expect]\nstderr = \"err.expected\"\n",
            "stderr",
        ),
    ];
    for (head, key) in cases {
        let manifest = format!("{head}{PASS_PIN}");
        let error = load(SECTIONED, &manifest)
            .err()
            .expect("a removed key is refused");
        assert!(error.contains(&format!("`{key}`")), "{error}");
    }

    // A per-target pin's expect table refuses the key too.
    let pinned = "version = 1\ninput = \"main.fab\"\n[targets.interpreter]\n[targets.interpreter.expect]\nstdout = \"t.expected\"\n";
    let error = load(SECTIONED, pinned).err().expect("target pin refused");
    assert!(error.contains("`expect`"), "{error}");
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

fn single(input: &Path) -> Result<Case, String> {
    single_case(input, "interpreter").map_err(|error| error.message)
}

#[test]
fn a_bare_input_with_sections_uses_them() {
    let (_dir, input) = bare_input(SECTIONED);
    let case = single(&input).expect("sections are the oracle");
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(section_text(expect.stdout.as_ref()), Some("x\n"));
    assert_eq!(section_text(expect.stderr.as_ref()), Some("err\n"));
    assert_eq!(section_text(case.stdin.as_ref()), Some("in\n"));
}

#[test]
fn a_bare_input_without_sections_asserts_only_a_clean_exit() {
    let (dir, input) = bare_input("main {\n}\n");
    // A sidecar beside the input is not an oracle any more: it is not read.
    fs::write(input.with_extension("expected"), "x\n").expect("write sidecar");
    let case = single(&input).expect("a bare input needs no oracle");
    let expect = case.expect.as_ref().expect("default oracle");
    assert_eq!((expect.exit, expect.exit_nonzero), (0, false));
    assert!(expect.stdout.is_none() && expect.stderr.is_none());
    assert!(case.stdin.is_none());
    assert_eq!(case.dir, dir.path());
    assert!(matches!(case.target.outcome, Outcome::Pass));
}

#[test]
fn a_bare_input_with_only_a_stderr_section_does_not_compare_stdout() {
    let (_dir, input) = bare_input("main {\n}\n+++ text stderr\n\n");
    let case = single(&input).expect("stderr is the oracle");
    let expect = case.expect.as_ref().expect("oracle");
    assert!(expect.stdout.is_none());
    assert!(expect.stderr.is_some());
}

#[test]
fn a_bare_input_header_pins_its_runner_expectation() {
    let (_dir, input) =
        bare_input("+++ toml\ndiagnostics = [\"SEM002:unknown_type\"]\n+++ faber\nmain {}\n");
    let loaded = single(&input).expect("case-owned rejection oracle");
    assert_eq!(loaded.target.reject_tokens, ["SEM002:unknown_type"]);
    assert!(loaded.target.rejects);
}

#[test]
fn a_missing_bare_input_is_a_load_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(single(&dir.path().join("missing.fab")).is_err());
}

#[test]
fn a_manifestless_dir_with_one_source_names_it_the_case_input() {
    let dir = tempfile::tempdir().expect("tempdir");
    let case_dir = dir.path().join("reducta-range-kernel-en");
    fs::create_dir(&case_dir).expect("case directory");
    fs::write(
        case_dir.join("term.fab"),
        "+++ toml\nterm = \"term\"\n+++ faber\nmain {\n    print \"x\"\n}\n+++ text stdout\nx\n",
    )
    .expect("write source");
    let case = single(&case_dir).expect("the one source is the case input");
    assert_eq!(case.input, case_dir.join("term.fab"));
    assert_eq!(case.dir, case_dir);
    assert_eq!(case.id, case_dir.display().to_string());
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(section_text(expect.stdout.as_ref()), Some("x\n"));
}

#[test]
fn a_case_dir_with_a_main_fab_keeps_the_directory_as_the_input() {
    let dir = tempfile::tempdir().expect("tempdir");
    let case_dir = dir.path().join("a-package");
    fs::create_dir(&case_dir).expect("case directory");
    fs::write(
        case_dir.join("main.fab"),
        "+++ faber\nmain {\n    print \"x\"\n}\n+++ text stdout\nx\n",
    )
    .expect("write entry");
    fs::write(case_dir.join("helper.fab"), "+++ faber\nmain {\n}\n").expect("write helper");
    let case = single(&case_dir).expect("the package directory is the case input");
    assert_eq!(
        case.input, case_dir,
        "the fallback never fires beside main.fab"
    );
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(section_text(expect.stdout.as_ref()), Some("x\n"));
}

#[test]
fn a_manifestless_dir_with_tests_uses_the_entry_file() {
    let (dir, input) = bare_input("+++ faber\nmain {}\n+++ faber test\ntest \"example\" {}\n");
    let case = single(dir.path()).expect("directory case");
    assert_eq!(case.input, input);
    assert!(case.has_tests);
    assert_eq!(case.dir, dir.path());
    assert_eq!(
        super::package::test_input_route(dir.path(), false),
        super::package::TestInputRoute::ManifestLessDirectory
    );
    assert_eq!(
        super::package::test_input_route(&case.input, false),
        super::package::TestInputRoute::Package
    );
}

#[test]
fn a_manifest_backed_dir_with_tests_keeps_the_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir(dir.path().join("src")).expect("source directory");
    fs::write(
        dir.path().join("src/main.fab"),
        "+++ faber\nmain {}\n+++ faber test\ntest \"example\" {}\n",
    )
    .expect("entry");
    fs::write(dir.path().join("faber.toml"), SMOKE_MANIFEST).expect("manifest");
    let case = single(dir.path()).expect("package case");
    assert_eq!(case.input, dir.path());
    assert!(case.has_tests);
}

#[test]
fn a_manifestless_dir_with_two_sources_and_no_main_stays_unresolved() {
    let dir = tempfile::tempdir().expect("tempdir");
    let case_dir = dir.path().join("ambiguous");
    fs::create_dir(&case_dir).expect("case directory");
    fs::write(case_dir.join("one.fab"), "+++ faber\nmain {\n}\n").expect("write one");
    fs::write(case_dir.join("two.fab"), "+++ faber\nmain {\n}\n").expect("write two");
    let case = single(&case_dir).expect("today's behavior: an all-default case");
    assert_eq!(case.input, case_dir, "no source is chosen");
    let expect = case.expect.as_ref().expect("default oracle");
    assert!(expect.stdout.is_none(), "no sections were read");
}

#[test]
fn the_reducta_range_kernel_case_dir_resolves_its_one_source() {
    let case_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/reducta-range-kernel-en");
    let case = single(&case_dir).expect("the case dir resolves to its only source");
    assert_eq!(
        case.input.file_name().and_then(std::ffi::OsStr::to_str),
        Some("reducta-range-kernel-en.fab")
    );
    assert_eq!(case.dir, case_dir);
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(
        section_text(expect.stdout.as_ref()),
        Some("2.5\n3.5\n0.5\n-3.0\n")
    );
}

#[test]
fn a_bare_package_case_reads_its_manifest_args() {
    let dir = tempfile::tempdir().expect("tempdir");
    let package = dir.path().join("a1-rowops");
    fs::create_dir_all(package.join("src")).expect("package dirs");
    fs::write(package.join("faber.toml"), SMOKE_MANIFEST).expect("manifest");
    fs::write(
        package.join("src").join("main.fab"),
        "+++ toml\n[case]\nargs = [\"header\"]\n+++ faber\nmain {\n}\n+++ text stdout\n\n",
    )
    .expect("entry");
    fs::write(
        package.join("case.toml"),
        "version = 1\ninput = \".\"\nargs = [\"6\"]\n",
    )
    .expect("case manifest");
    let case = single(&package).expect("a bare package manifest is its case");
    assert_eq!(case.id, "a1-rowops");
    assert_eq!(case.dir, package);
    assert_eq!(case.args, ["6"], "the manifest args, not the entry header");
}

/// A suite-shaped tree holding one file `cases/<sub>/<name>.fab`: returns the temp dir, the cases
/// root, and the file, which `parse_source_case` takes.
fn source_in_suite(sub: &str, name: &str, source: &str) -> (tempfile::TempDir, PathBuf, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let cases = dir.path().join("cases");
    let folder = cases.join(sub);
    fs::create_dir_all(&folder).expect("case folder");
    let file = folder.join(name);
    fs::write(&file, source).expect("write source");
    (dir, cases, file)
}

fn load_source(source: &str, target: &str) -> Result<Case, String> {
    let (_dir, cases, file) = source_in_suite("group", "probe.fab", source);
    parse_source_case(&file, &cases, target, &BTreeMap::new())
}

#[test]
fn a_single_file_case_is_its_own_input_and_pins_an_ordinary_pass() {
    let (_dir, cases, file) = source_in_suite("group/nested", "probe.fab", SECTIONED);
    let case = parse_source_case(&file, &cases, "interpreter", &BTreeMap::new()).expect("loads");
    assert_eq!(case.id, "group/nested/probe.fab");
    assert_eq!(case.input, file);
    assert_eq!(case.dir, file.parent().expect("parent"));
    assert!(matches!(case.target.outcome, Outcome::Pass));
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(section_text(expect.stdout.as_ref()), Some("x\n"));
    assert_eq!(section_text(case.stdin.as_ref()), Some("in\n"));

    // No sections and no header: only a clean exit is asked, and that loads without check_only.
    let plain = load_source("main {\n}\n", "interpreter").expect("a bare file is a case");
    let expect = plain.expect.as_ref().expect("default oracle");
    assert!(expect.stdout.is_none() && expect.stderr.is_none() && !expect.check_only);
}

#[test]
fn a_single_file_case_header_carries_the_case_options() {
    let source = "+++ toml\nlocale = \"en\"\ncategory = \"corpus-category\"\nkind = \"keyword\"\n[case]\ngroup = \"language\"\ncategory = \"numbers\"\ndomain = \"core\"\nargs = [\"one\", \"two\"]\n[case.expect]\nexit = 3\nstdout_contains = \"x\"\n+++ faber\nmain {\n}\n";
    let (_dir, cases, file) = source_in_suite("g", "probe.fab", source);
    let groups = BTreeMap::from([(
        "language".to_owned(),
        BTreeMap::from([("interpreter".to_owned(), TargetExpectation::pass())]),
    )]);
    let case = parse_source_case(&file, &cases, "interpreter", &groups).expect("header loads");
    assert_eq!(case.category.as_deref(), Some("numbers"));
    assert_eq!(case.domain.as_deref(), Some("core"));
    assert_eq!(case.args, ["one", "two"]);
    let expect = case.expect.as_ref().expect("oracle");
    assert_eq!(expect.exit, 3);
    assert_eq!(expect.stdout_contains.as_deref(), Some("x"));
}

#[test]
fn the_rest_of_the_header_is_ignored_and_an_unknown_case_key_is_refused() {
    // The corpus/compiler half of the header is not case schema; only the `[case]`
    // table and the reject-oracle `diagnostics` key are. `diagnostics` has its own
    // tests below.
    let ignored = "+++ toml\ncategory = \"c\"\nkind = \"k\"\nexplains = [\"a\"]\n\
term = \"axis\"\n+++ faber\nmain {\n}\n";
    assert!(load_source(ignored, "interpreter").is_ok());

    let unknown = "+++ toml\n[case]\ncatagory = \"typo\"\n+++ faber\nmain {\n}\n";
    let error = load_source(unknown, "interpreter")
        .err()
        .expect("unknown key");
    assert!(error.contains("`catagory`"), "{error}");
    assert!(error.contains("group/probe.fab"), "{error}");

    // The keys that locate a manifest case do not belong to a file that is its own case, and the
    // file-path keys are gone from the oracle table.
    for key in ["id = \"x\"", "input = \"y\"", "version = 1"] {
        let source = format!("+++ toml\n[case]\n{key}\n+++ faber\nmain {{\n}}\n");
        assert!(load_source(&source, "interpreter").is_err(), "{key}");
    }
    let path_key = "+++ toml\n[case.expect]\nstdout = \"out.expected\"\n+++ faber\nmain {\n}\n";
    let error = load_source(path_key, "interpreter")
        .err()
        .expect("path key");
    assert!(error.contains("`stdout`"), "{error}");
}

#[test]
fn target_specific_oracle_scopes_complex_flatten_refusal() {
    // This module ships in the public tree, where `corpus/behavior` is private, so
    // the cases it loads are the crate-local copies under `tests/fixtures/corpus-runner/`.
    // The flatten sample keeps the clif-only refusal oracle this test scopes; the corpus
    // case it came from is an accepting case since the bridge learned the flatten.
    let source = include_str!(
        "../../../faber/tests/fixtures/corpus-runner/target-scoped-clif-flatten-refusal/main.fab"
    );
    let clif = load_source(source, "clif-jit").expect("clif case loads");
    let expected = clif.expect.as_ref().expect("clif oracle");
    assert!(expected.exit_nonzero);
    assert_eq!(
        expected.stderr_contains,
        ["E0002", "complex tensor flatten"]
    );
    assert!(
        super::judge_compile_reject_expectation(&clif, "E0002 complex tensor flatten").is_some()
    );
    assert!(super::judge_compile_reject_expectation(&clif, "E0002 unrelated").is_none());
    for target in ["interpreter", "rust"] {
        let case = load_source(source, target).expect("neighbor loads");
        assert!(matches!(case.target.outcome, Outcome::Pass));
        let expected = case.expect.as_ref().expect("default oracle");
        assert!(!expected.exit_nonzero);
        assert!(expected.stderr_contains.is_empty());
    }
    let other = "+++ toml\n[case.targets.interpreter.expect]\nexit_nonzero = true\nstderr_contains = 'neighbor'\n+++ faber\nmain {}\n";
    let clif = load_source(other, "clif-jit").expect("no oracle inheritance");
    assert!(!clif.expect.as_ref().unwrap().exit_nonzero);
    let conflicting = source.replace(
        "locale = \"en\"",
        "locale = \"en\"\ndiagnostics = [\"E0002\"]",
    );
    assert!(
        load_source(&conflicting, "clif-jit")
            .err()
            .expect("conflicting oracles are rejected")
            .contains("conflicts with diagnostics")
    );
}

#[test]
fn output_read_refusal_oracle_is_specific_to_clif_jit() {
    let source = include_str!(
        "../../../faber/tests/fixtures/corpus-runner/reading-a-whole-tensor-output-parameter-is-refused/main.fab"
    );
    let clif = load_source(source, "clif-jit").expect("clif case loads");
    let expected = clif.expect.as_ref().expect("clif oracle");
    assert!(expected.exit_nonzero);
    assert_eq!(
        expected.stderr_contains,
        [
            "E_DEVICE_UNSUPPORTED",
            "reads its output parameter",
            "a subchain output parameter is write-only",
        ]
    );
    for target in ["interpreter", "rust"] {
        let case = load_source(source, target).expect("native case loads");
        let expected = case.expect.as_ref().expect("native oracle");
        assert!(expected.exit_nonzero);
        assert_eq!(
            expected.stderr_contains,
            ["E0051", "reads its output parameter"]
        );
    }
}

#[test]
fn a_header_diagnostics_key_is_the_reject_oracle_for_every_target() {
    let source = "+++ toml\ndiagnostics = [\"SEM005:ad_route_duplicate\"]\n+++ faber\n\
@ ad 'x:y'\n";
    for target in ["interpreter", "clif-jit", "go"] {
        let case = load_source(source, target).expect("the header oracle loads");
        assert!(
            case.target.rejects,
            "{target}: refusal is the tested behavior"
        );
        assert_eq!(
            case.target.reject_tokens,
            ["SEM005:ad_route_duplicate"],
            "{target}: the tokens ride the synthesized pin"
        );
        assert_eq!(
            case.target.phase, None,
            "{target}: reject oracle is phase-independent"
        );
    }
    // No key and no pin: the ordinary pass default, unchanged.
    let plain = load_source(
        "+++ toml\nterm = \"x\"\n+++ faber\nmain {\n}\n",
        "interpreter",
    )
    .expect("a header without the key is ordinary");
    assert!(plain.target.reject_tokens.is_empty());
    assert!(matches!(plain.target.outcome, Outcome::Pass));
}

#[test]
fn a_singular_header_diagnostic_is_the_reject_oracle() {
    let source = "+++ toml\nno_expected = \"rejects\"\ndiagnostic = \"SEM011:loop_collection_shape_change\"\n[case.expect]\ncheck_only = true\n+++ faber\nmain {\n}\n";
    let case = load_source(source, "clif-jit").expect("the declared refusal loads");
    assert!(case.target.rejects, "refusal is the tested behavior");
    assert_eq!(
        case.target.reject_tokens,
        ["SEM011:loop_collection_shape_change"]
    );
    assert!(case.expect.as_ref().expect("expectation").check_only);

    // Both spellings name the same oracle; a repeated identity is collapsed.
    let both = "+++ toml\ndiagnostic = \"SEM011:x\"\ndiagnostics = [\"SEM011:x\", \"SEM010:y\"]\n+++ faber\nmain {\n}\n";
    let case = load_source(both, "clif-jit").expect("both spellings load");
    assert_eq!(case.target.reject_tokens, ["SEM011:x", "SEM010:y"]);
}

#[cfg(unix)]
#[test]
fn selected_gradient_exemplar_resolves_the_shared_rejection_for_every_target() {
    use std::os::unix::process::ExitStatusExt;

    let suite = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let token =
        radix::module::diagnostics::DiagnosticId::SemanticGradientExpressionUnsupported.code();
    for target in ["c", "clif", "go", "python", "rust", "ts", "interpreter"] {
        let loaded = super::load_suite(&suite, target)
            .unwrap_or_else(|error| panic!("{target}: reference suite loads: {error}"));
        let case = loaded
            .cases
            .iter()
            .find(|case| case.id == "reject/gradient/selected-gradient-reject.fab")
            .unwrap_or_else(|| panic!("{target}: selected-gradient exemplar exists"));
        assert!(
            case.target.rejects,
            "{target}: shared oracle is a rejection"
        );
        assert_eq!(
            case.target.reject_tokens,
            [token],
            "{target}: shared identity"
        );
        assert_eq!(
            case.target.phase, None,
            "{target}: reject oracle is phase-independent"
        );

        let refusal = Output {
            status: ExitStatus::from_raw(65 << 8),
            stdout: Vec::new(),
            stderr: format!("error[{token}] analysis").into_bytes(),
        };
        assert_eq!(
            super::judge_reject_tokens(case, &refusal),
            Some((
                "refused",
                Some(token.to_owned()),
                Some(super::RefusalClass::Designed)
            )),
            "{target}: the reference diagnostic is judged before the expected phase"
        );

        let successful_compile = Output {
            status: ExitStatus::from_raw(0),
            stdout: b"target output".to_vec(),
            stderr: Vec::new(),
        };
        assert_eq!(
            super::judge_reject_tokens(case, &successful_compile)
                .expect("the reject oracle judges a successful compilation")
                .0,
            "fail",
            "{target}: successful compilation is a negative witness"
        );

        let different_diagnostic = Output {
            status: ExitStatus::from_raw(65 << 8),
            stdout: Vec::new(),
            stderr: b"error[SEM009:other_issue] analysis".to_vec(),
        };
        assert_eq!(
            super::judge_reject_tokens(case, &different_diagnostic)
                .expect("the reject oracle judges a different diagnostic")
                .0,
            "fail",
            "{target}: a different diagnostic is a negative witness"
        );
    }
}

#[test]
fn an_explicit_pin_overrides_the_header_diagnostics_oracle() {
    let source = "+++ toml\ndiagnostics = [\"SEM005:x\"]\n[case.targets.interpreter]\ntimeout_secs = 7\n+++ faber\nmain {}\n";
    let case = load_source(source, "interpreter").expect("execution options coexist with oracle");
    assert_eq!(case.target.reject_tokens, ["SEM005:x"]);
    assert_eq!(case.timeout, Duration::from_secs(7));
    let rejected = source.replace("timeout_secs = 7", "outcome = \"not-applicable\"");
    let error = load_source(&rejected, "interpreter")
        .err()
        .expect("an outcome cannot override the oracle");
    assert!(error.contains("outcome"), "{error}");
}

#[test]
fn a_malformed_header_diagnostics_key_is_a_load_error() {
    for bad in [
        "diagnostics = \"SEM005:x\"",
        "diagnostics = []",
        "diagnostics = [7]",
        "diagnostics = [\"SEM005.x\"]",
        "diagnostics = [\"error[SEM005:x]\"]",
        "diagnostics = [\"sem005:x\"]",
        "diagnostics = [\":x\"]",
        "diagnostics = [\"SEM005:\"]",
    ] {
        let source = format!("+++ toml\n{bad}\n+++ faber\nmain {{\n}}\n");
        let error = load_source(&source, "interpreter").err().expect(bad);
        assert!(error.contains("diagnostics"), "{bad}: {error}");
        assert!(error.contains("group/probe.fab"), "{bad}: {error}");
    }
    // A duplicate token is collapsed, not refused: the oracle is the set of tokens.
    let twin = "+++ toml\ndiagnostics = [\"SEM005:x\", \"SEM005:x\"]\n+++ faber\nmain {\n}\n";
    let case = load_source(twin, "interpreter").expect("duplicates collapse");
    assert_eq!(case.target.reject_tokens, ["SEM005:x"]);
}

#[test]
fn behavior_suite_headers_load_for_clif_jit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let loaded = super::load_suite(&root, "clif-jit")
        .unwrap_or_else(|error| panic!("behavior suite: {error}"));
    let lockstep = loaded
        .cases
        .iter()
        .find(|case| case.id == "lockstep/unequal-lengths-abort-before-the-first-row/main.fab")
        .expect("lockstep case must be discovered");
    assert!(lockstep.target.rejects);
    assert_eq!(lockstep.target.reject_tokens, ["E0924"]);
    for id in [
        "ad-activation/backward-nonunit-gradient/main.fab",
        "ad-serve/a-prelaunch-throw-in-a-launched-kernel-is-the-handlers-error/main.fab",
        "bounded-value/copy-independence/main.fab",
        "byte-slice-view/byte-slice-view-fails-alternate-exit/main.fab",
        "byte-slice-view/byte-slice-view-valid-offset/main.fab",
        "tensor-lift/a-wide-scalar-rounds-to-the-element-width-before-the-operation/main.fab",
    ] {
        assert!(
            loaded.cases.iter().any(|case| case.id == id),
            "missing behavior case {id}"
        );
    }
}

/// The bounded copy-with-changes independence case is the after-merge verification target of the
/// ruled explicit-value family, and its check names the behavior suite root with a `--filter`
/// substring: the `bounded-value` group directory is not a suite root, so pointing `--filter` at
/// it is a usage refusal. The substring must resolve to exactly that one case, so the check
/// never widens onto a neighbouring case id.
#[test]
fn the_bounded_copy_with_changes_independence_filter_selects_one_behavior_case() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let suite = super::load_suite(&root, "clif-jit")
        .unwrap_or_else(|error| panic!("behavior suite: {error}"));
    let selectors = super::selection::Selectors {
        filter: Some("copy-with-changes-independence".to_owned()),
        ..Default::default()
    };
    let selected = super::selection::select(suite.cases, suite.domains.as_ref(), &selectors)
        .unwrap_or_else(|error| match error {
            super::selection::SelectionError::Usage(reason)
            | super::selection::SelectionError::Empty(reason) => {
                panic!("copy-with-changes-independence selection: {reason}")
            }
        });
    let ids: Vec<&str> = selected.iter().map(|case| case.id.as_str()).collect();
    assert_eq!(
        ids,
        ["bounded-value/copy-with-changes-independence/main.fab"],
        "the filter substring must select exactly the independence case"
    );
}

#[test]
fn the_legacy_header_pair_carries_a_case_table_too() {
    let source = "+++\n[case]\nargs = [\"payload\"]\n+++\nmain {}\n";
    let case = load_source(source, "interpreter").expect("legacy header loads");
    assert_eq!(case.args, ["payload"]);
    assert!(matches!(case.target.outcome, Outcome::Pass));
}

#[test]
fn a_single_file_target_pin_is_honoured_and_rejects_keeps_its_label() {
    for outcome in ["pass", "known-fail", "rejects", "not-applicable"] {
        let source = format!(
            "+++ toml\n[case.targets.interpreter]\noutcome = {outcome:?}\n+++ faber\nmain {{}}\n"
        );
        for target in ["interpreter", "clif-jit", "go"] {
            let error = load_source(&source, target)
                .err()
                .expect("outcomes are not target options");
            assert!(error.contains("outcome"), "{target}: {error}");
        }
    }
}

#[test]
fn a_single_file_default_pin_serves_unnamed_targets_before_the_group() {
    let source = "+++ toml\n[case.default]\noutcome = \"not-applicable\"\nreason = \"fallback\"\n+++ faber\nmain {}\n";
    for target in ["interpreter", "go", "anything"] {
        let error = load_source(source, target)
            .err()
            .expect("case defaults cannot pin outcomes");
        assert!(error.contains("default"), "{target}: {error}");
    }
}

#[test]
fn a_single_file_group_pin_applies_when_the_case_names_no_pin() {
    let (_dir, cases, file) = source_in_suite(
        "g",
        "probe.fab",
        "+++ toml\n[case]\ngroup = \"language\"\n+++ faber\nmain {\n}\n",
    );
    let mut pin = TargetExpectation::pass();
    pin.timeout_secs = Some(7);
    let groups = BTreeMap::from([(
        "language".to_owned(),
        BTreeMap::from([("go".to_owned(), pin)]),
    )]);
    let case = parse_source_case(&file, &cases, "go", &groups).expect("group pin");
    assert_eq!(case.timeout, Duration::from_secs(120));
    // A target the group does not pin falls to the ordinary pass.
    let case = parse_source_case(&file, &cases, "ts", &groups).expect("ordinary pass");
    assert_eq!(case.timeout, Duration::from_secs(120));
}

#[test]
fn timeout_known_fail_pins_require_run_bound_and_no_diagnostic_or_output_oracles() {
    let source = "+++ toml\n[case.targets.interpreter]\ntimeout_secs = 1\n+++ faber\nmain {}\n";
    assert_eq!(
        load_source(source, "interpreter")
            .expect("positive bound")
            .timeout,
        Duration::from_secs(1)
    );
    for field in [
        "outcome = 'known-fail'",
        "phase = 'run'",
        "failure_kind = 'timeout'",
        "diagnostic_contains = 'slow'",
        "observed_exit = 1",
    ] {
        let source = source.replace("timeout_secs = 1", &format!("timeout_secs = 1\n{field}"));
        let error = load_source(&source, "interpreter")
            .err()
            .expect("outcome field rejected");
        assert!(
            error.contains(field.split(' ').next().expect("field name")),
            "{error}"
        );
    }
    let error = load_source(
        &source.replace("timeout_secs = 1", "timeout_secs = 0"),
        "interpreter",
    )
    .err()
    .expect("zero bound");
    assert!(error.contains("timeout_secs must be positive"), "{error}");
}

#[test]
fn a_single_file_pin_still_goes_through_the_shared_validation() {
    let source =
        "+++ toml\n[case.targets.interpreter]\noutcome = \"known-fail\"\n+++ faber\nmain {\n}\n";
    let error = load_source(source, "interpreter")
        .err()
        .expect("known-fail needs an oracle");
    assert!(error.contains("outcome"), "{error}");
    assert!(error.contains("group/probe.fab"), "{error}");
}

#[cfg(unix)]
#[test]
fn a_header_reject_oracle_judges_by_its_tokens() {
    use std::os::unix::process::ExitStatusExt;
    let mut reject = case(&[]);
    reject.target.outcome = Outcome::Rejects;
    reject.target.rejects = true;
    reject.target.reject_tokens = vec!["SEM005:x".to_owned(), "SEM010:y".to_owned()];
    let output = |code: i32, stdout: &str, stderr: &str| std::process::Output {
        status: std::process::ExitStatus::from_raw(code << 8),
        stdout: stdout.as_bytes().to_vec(),
        stderr: stderr.as_bytes().to_vec(),
    };
    use super::judge_reject_tokens;
    // Refused with every token, on either stream: the rejection is the oracle.
    let (status, reason, refusal) = judge_reject_tokens(
        &reject,
        &output(1, "", "error[SEM005:x]\nerror[SEM010:y]\n"),
    )
    .expect("judged");
    assert_eq!(refusal, Some(super::RefusalClass::Designed));
    assert_eq!(
        (status, reason.as_deref()),
        ("refused", Some("SEM005:x, SEM010:y"))
    );
    let (status, reason, _) =
        judge_reject_tokens(&reject, &output(1, "error[SEM005:x] error[SEM010:y]", ""))
            .expect("judged");
    assert_eq!(
        (status, reason.as_deref()),
        ("refused", Some("SEM005:x, SEM010:y"))
    );
    // A clean exit is an unexpected pass; a refusal missing a token names it.
    assert_eq!(
        judge_reject_tokens(&reject, &output(0, "", ""))
            .expect("judged")
            .0,
        "fail"
    );
    let (status, reason, refusal) =
        judge_reject_tokens(&reject, &output(1, "", "error[SEM005:x]\n")).expect("judged");
    assert_eq!(status, "fail");
    assert_eq!(refusal, None);
    assert_eq!(
        reason.as_deref(),
        Some("reject diagnostic token(s) missing: SEM010:y")
    );
    // No tokens: the oracle is absent and the caller's own judge applies.
    let mut plain = case(&[]);
    plain.target.reject_tokens = Vec::new();
    assert!(judge_reject_tokens(&plain, &output(1, "", "")).is_none());
}

#[cfg(unix)]
#[test]
fn a_header_reject_oracle_also_pins_an_optional_rendered_stderr_reason() {
    use std::os::unix::process::ExitStatusExt;
    let mut reject = case(&[]);
    reject.target.outcome = Outcome::Rejects;
    reject.target.rejects = true;
    reject.target.reject_tokens = vec!["SEM010:filum_independence_unproven".to_owned()];
    reject.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["independence: outer_local_mutation".to_owned()],
        check_only: true,
    });
    let output = |stderr: &str| std::process::Output {
        status: std::process::ExitStatus::from_raw(1 << 8),
        stdout: Vec::new(),
        stderr: stderr.as_bytes().to_vec(),
    };

    let (status, reason, refusal) = super::judge_reject_tokens(
        &reject,
        &output("error[SEM010:filum_independence_unproven]\nmessage: cannot prove thread iteration independence: outer_local_mutation\n"),
    )
    .expect("diagnostic oracle applies");
    assert_eq!(refusal, Some(super::RefusalClass::Designed));
    assert_eq!(
        (status, reason.as_deref()),
        ("refused", Some("SEM010:filum_independence_unproven"))
    );

    let (status, reason, _) = super::judge_reject_tokens(
        &reject,
        &output("error[SEM010:filum_independence_unproven]\nmessage: cannot prove thread iteration independence: a_different_reason\n"),
    )
    .expect("diagnostic oracle applies");
    assert_eq!(status, "fail");
    assert_eq!(
        reason.as_deref(),
        Some("reject stderr fragment missing: independence: outer_local_mutation")
    );
}

#[test]
fn a_package_envelope_capability_issue_is_a_named_refusal() {
    for issue in ["leaf_unsupported_on_target", "clif-subset"] {
        let diagnostics = format!(
            "error[PKG001:{issue}] codegen /p/main.fab\nmessage: code generation failed: declined\n"
        );
        let (status, reason, refusal) = super::judge_compile_failure(&case(&[]), &diagnostics);
        assert_eq!(status, "refused", "{issue}");
        assert_eq!(refusal, Some(super::RefusalClass::Never), "{issue}");
        assert!(
            reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with(&format!("PKG001:{issue}"))),
            "{issue}"
        );
    }
    // A package failure that names no capability stays an unexplained failure.
    let (status, _, _) = super::judge_compile_failure(
        &case(&[]),
        "error[PKG001:unknown_library_module] tool /p/main.fab\nmessage: unknown module\n",
    );
    assert_eq!(status, "fail");
}

#[test]
fn refusal_classes_distinguish_designed_not_yet_and_never() {
    // A not-yet feature refuses under any uppercase-alphanumeric code when its issue says so.
    let not_yet = "error[CODEGEN001:clif_x_not_yet] codegen /p/main.fab\nmessage: declined\n";
    let (status, _, refusal) = super::judge_compile_failure(&case(&[]), not_yet);
    assert_eq!(status, "refused");
    assert_eq!(refusal, Some(super::RefusalClass::NotYet));

    // The specified package diagnostic is a not-yet refusal despite its different suffix.
    let mutable_payload =
        "error[PKG001:rust_mutable_payload_binding_not_built] codegen /p/main.fab\n";
    let (status, _, refusal) = super::judge_compile_failure(&case(&[]), mutable_payload);
    assert_eq!(status, "refused");
    assert_eq!(refusal, Some(super::RefusalClass::NotYet));
    let unrelated = "error[PKG001:rust_other_binding_not_built] codegen /p/main.fab\n";
    assert_eq!(
        super::judge_compile_failure(&case(&[]), unrelated).0,
        "fail"
    );

    // A named target-bound refusal has no not-yet suffix: it will never run on that target.
    let never = "error[SEM017:import_target_bound] analysis /p/main.fab\nmessage: declined\n";
    let (status, _, refusal) = super::judge_compile_failure(&case(&[]), never);
    assert_eq!(status, "refused");
    assert_eq!(refusal, Some(super::RefusalClass::Never));

    // The case's own reject oracle is a designed refusal.
    let mut reject = case(&[]);
    reject.target.reject_tokens = vec!["SEM005:x".to_owned()];
    let (status, _, refusal) = super::judge_compile_failure(&reject, "error[SEM005:x]\n");
    assert_eq!(status, "refused");
    assert_eq!(refusal, Some(super::RefusalClass::Designed));
}

#[test]
fn refusal_tally_counts_classes_and_stamps_the_row() {
    let mut tally = super::RefusalTally::default();
    let mut rows = [
        ("refused", Some(super::RefusalClass::Designed)),
        ("refused", Some(super::RefusalClass::NotYet)),
        ("refused", Some(super::RefusalClass::Never)),
        ("pass", None),
    ];
    for (status, class) in &mut rows {
        let mut row = serde_json::json!({"status": status});
        super::stamp_refusal(&mut row, *class);
        tally.record(&mut row);
        if *status == "refused" {
            assert_eq!(row["refusal"], class.expect("refused row").label());
        } else {
            assert!(row.get("refusal").is_none());
        }
    }
    assert_eq!(tally.total(), 3);
    assert_eq!(tally.designed(), 1);
    assert_eq!(tally.not_yet(), 1);
    assert_eq!(tally.never(), 1);
}

#[test]
fn refusal_tally_tracks_per_feature_counts_for_capability_refusals() {
    let mut tally = super::RefusalTally::default();
    let cases = [
        (Some(super::RefusalClass::Designed), "E0324", None),
        (
            Some(super::RefusalClass::NotYet),
            "build failed: lir:runtime-call-format: error: unsupported MIR feature `runtime-call-format` in main",
            Some("lir:runtime-call-format"),
        ),
        (
            Some(super::RefusalClass::NotYet),
            "build failed: lir:runtime-call-format: error: unsupported MIR feature `runtime-call-format` in helper",
            Some("lir:runtime-call-format"),
        ),
        (
            Some(super::RefusalClass::NotYet),
            "build failed: missing:i128-arith-v1: error[E1979] target=isa tier=lir family=canonical version=1 missing=i128-arith-v1: plugin `isa`",
            Some("missing:i128-arith-v1"),
        ),
    ];
    for (class, reason, expected_feature) in cases {
        let mut row = serde_json::json!({"status": "refused", "reason": reason});
        super::stamp_refusal(&mut row, class);
        tally.record(&mut row);
        assert_eq!(
            row.get("refusal_feature").and_then(|v| v.as_str()),
            expected_feature
        );
    }
    assert_eq!(tally.by_feature().get("lir:runtime-call-format"), Some(&2));
    assert_eq!(tally.by_feature().get("missing:i128-arith-v1"), Some(&1));
    assert_eq!(
        tally.format_by_feature(),
        "lir:runtime-call-format=2, missing:i128-arith-v1=1"
    );
}

#[test]
fn a_compile_time_rejection_matching_the_case_oracle_passes() {
    let mut reject = case(&[]);
    reject.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: vec!["itera_lockstep_length_mismatch".to_owned()],
        check_only: false,
    });
    let diagnostics = "error[SEM010:itera_lockstep_length_mismatch] analysis /p/main.fab\nmessage: lockstep sources have different lengths\n";
    let (status, reason, refusal) = super::judge_compile_failure(&reject, diagnostics);
    assert_eq!(status, "pass");
    assert_eq!(refusal, None);
    assert!(
        reason
            .as_deref()
            .is_some_and(|reason| reason.contains("itera_lockstep_length_mismatch")),
        "{reason:?}"
    );

    // A missing fragment or a clean-exit oracle still fails: the case must declare the rejection.
    let other = "error[SEM010:different] analysis /p/main.fab\n";
    assert_eq!(super::judge_compile_failure(&reject, other).0, "fail");
    let mut passing = reject;
    passing.expect.as_mut().expect("expectation").exit_nonzero = false;
    assert_eq!(
        super::judge_compile_failure(&passing, diagnostics).0,
        "fail"
    );
}

#[test]
fn a_suite_cases_dir_may_point_outside_the_suite_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let container = dir.path().join("container").join("borrow-alias");
    fs::create_dir_all(&container).expect("container group");
    fs::write(container.join("probe.fab"), "main {\n}\n").expect("case");
    let suite = dir.path().join("suite");
    fs::create_dir(&suite).expect("suite dir");
    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \"../container\"\n",
    )
    .expect("suite manifest");
    let loaded = super::load_suite(&suite, "interpreter")
        .map_err(|error| error.message)
        .expect("the suite serves the container");
    assert_eq!(loaded.cases.len(), 1);
    assert_eq!(loaded.cases[0].id, "borrow-alias/probe.fab");
    // An absolute cases_dir stays refused: a suite manifest remains portable.
    fs::write(
        suite.join("corpus.toml"),
        format!(
            "version = 1\ncases_dir = {:?}\n",
            dir.path().join("container").display().to_string()
        ),
    )
    .expect("rewrite");
    assert!(
        super::load_suite(&suite, "interpreter")
            .map(|_| ())
            .is_err()
    );
}

#[test]
fn a_package_directory_is_a_case_with_its_entry_header_as_oracle() {
    let dir = tempfile::tempdir().expect("tempdir");
    let suite = dir.path().join("norma");
    let package = suite.join("clock").join("clock-routes");
    fs::create_dir_all(package.join("src")).expect("package dirs");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"clock-routes\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\ntarget = \"rust\"\nkind = \"bin\"\n",
    )
    .expect("manifest");
    fs::write(
        package.join("src").join("main.fab"),
        "+++ toml\n[case.expect]\nexit = 3\n\n+++ text stdout\ntick\n\n+++ faber\nincipit {\n}\n",
    )
    .expect("entry");
    // A sibling source in the package is part of the package, not a case of its own.
    fs::write(package.join("src").join("helper.fab"), "functio f() {\n}\n").expect("helper");
    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\n",
    )
    .expect("suite");
    let loaded = super::load_suite(&suite, "interpreter")
        .map_err(|error| error.message)
        .expect("the package is a case");
    assert_eq!(loaded.cases.len(), 1);
    let case = &loaded.cases[0];
    assert_eq!(case.id, "clock/clock-routes");
    assert_eq!(case.input, package);
    let expect = case
        .expect
        .as_ref()
        .expect("the entry header's [case.expect]");
    assert_eq!(expect.exit, 3);
    assert!(
        expect.stdout.is_some(),
        "the entry's stdout section is the golden"
    );
}

#[test]
fn a_suite_builds_under_the_configured_target_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let repo = fs::canonicalize(dir.path()).expect("canonical tempdir");
    fs::create_dir(repo.join(".git")).expect("repository marker");
    let suite = repo.join("corpus").join("behavior");
    fs::create_dir_all(&suite).expect("suite dir");
    let workspace = super::suite_workspace(&suite);
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join("target"));
    assert_eq!(workspace, target_dir.join("corpus/corpus/behavior"));
    assert!(!workspace.starts_with(&suite));
}

#[cfg(unix)]
#[test]
fn section_goldens_are_judged_under_the_section_whitespace_rule() {
    use std::os::unix::process::ExitStatusExt;
    let mut pinned = case(&[]);
    pinned.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("total 42  \n\n")),
        stderr: Some(Fixture::text("\nwarn")),
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let run = |stdout: &str, stderr: &str| {
        let output = std::process::Output {
            status: std::process::ExitStatus::from_raw(0),
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
        };
        let expected = pinned.expect.as_ref().expect("oracle");
        let stdout = expected.stdout.as_ref().map(Fixture::read);
        let stderr = expected.stderr.as_ref().map(Fixture::read);
        judge_pass(&pinned, stdout.as_ref(), stderr.as_ref(), &output)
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

#[cfg(unix)]
#[test]
fn a_missing_section_is_not_compared_whatever_the_program_prints() {
    use std::os::unix::process::ExitStatusExt;
    let mut unchecked = case(&[]);
    unchecked.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: None,
        stderr: Some(Fixture::text("")),
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let output = |stdout: &str, stderr: &str| std::process::Output {
        status: std::process::ExitStatus::from_raw(0),
        stdout: stdout.as_bytes().to_vec(),
        stderr: stderr.as_bytes().to_vec(),
    };
    let stderr = unchecked
        .expect
        .as_ref()
        .and_then(|item| item.stderr.as_ref())
        .map(Fixture::read);
    let judged = judge_pass(&unchecked, None, stderr.as_ref(), &output("noise\n", ""));
    assert_eq!(
        judged.0, "pass",
        "stdout has no section, so any stdout passes"
    );
    let judged = judge_pass(&unchecked, None, stderr.as_ref(), &output("", "noise"));
    assert_eq!(judged, ("fail", Some("stderr mismatch".to_owned())));
}

#[cfg(unix)]
#[test]
fn an_empty_text_section_expects_an_exactly_empty_stream_on_both_streams() {
    // A present-but-empty text section asserts its stream is exactly empty at run
    // (operator decision 2026-11-04): empty AFTER the section whitespace rule, so
    // whitespace-only output passes and any visible character fails — on either
    // stream, independently of the other.
    use std::os::unix::process::ExitStatusExt;
    let mut empty = case(&[]);
    empty.expect = Some(Expected {
        exit: 0,
        exit_nonzero: false,
        stdout: Some(Fixture::text("")),
        stderr: Some(Fixture::text("")),
        stdout_contains: None,
        stderr_contains: Vec::new(),
        check_only: false,
    });
    let output = |stdout: &str, stderr: &str| std::process::Output {
        status: std::process::ExitStatus::from_raw(0),
        stdout: stdout.as_bytes().to_vec(),
        stderr: stderr.as_bytes().to_vec(),
    };
    let expected = empty.expect.as_ref().expect("oracle");
    let stdout = expected.stdout.as_ref().map(Fixture::read);
    let stderr = expected.stderr.as_ref().map(Fixture::read);
    // Empty streams satisfy both empty sections.
    assert_eq!(
        judge_pass(&empty, stdout.as_ref(), stderr.as_ref(), &output("", "")).0,
        "pass"
    );
    // Whitespace-only output normalizes to empty, so it satisfies them too.
    assert_eq!(
        judge_pass(
            &empty,
            stdout.as_ref(),
            stderr.as_ref(),
            &output("  \r\n\n", "\t\n")
        )
        .0,
        "pass"
    );
    // Any visible character on either stream fails that stream's section.
    assert_eq!(
        judge_pass(&empty, stdout.as_ref(), stderr.as_ref(), &output("x", "")),
        ("fail", Some("stdout mismatch".to_owned()))
    );
    assert_eq!(
        judge_pass(
            &empty,
            stdout.as_ref(),
            stderr.as_ref(),
            &output("", "cave")
        ),
        ("fail", Some("stderr mismatch".to_owned()))
    );
}

#[test]
fn manifest_backed_euler_suites_discover_named_cases() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    // The whole authored inventory, not a spot check: every reader locale binds
    // `ℯ` and leaves it unbound, en and la also run it, and the reference
    // exemplar keeps the π and exp oracle. The reopened failure mode was a
    // silent no-case discovery, so an under-discovery must fail here.
    let euler = [
        "ar/main.fab",
        "ar-unbound/main.fab",
        "en/main.fab",
        "en-runtime/main.fab",
        "en-unbound/main.fab",
        "hi/main.fab",
        "hi-unbound/main.fab",
        "la/main.fab",
        "la-runtime/main.fab",
        "la-unbound/main.fab",
        "th-TH/main.fab",
        "th-TH-unbound/main.fab",
        "vi/main.fab",
        "vi-unbound/main.fab",
        "zh-Hans/main.fab",
        "zh-Hans-unbound/main.fab",
        "zh-Hant/main.fab",
        "zh-Hant-unbound/main.fab",
    ];
    let path = root.join("behavior/euler-identifier");
    assert!(path.join("corpus.toml").is_file(), "euler suite: manifest");
    let loaded =
        super::load_suite(&path, "clif-jit").unwrap_or_else(|error| panic!("euler suite: {error}"));
    let mut ids: Vec<_> = loaded.cases.iter().map(|case| case.id.as_str()).collect();
    ids.sort_unstable();
    let mut expected = euler.to_vec();
    expected.sort_unstable();
    assert_eq!(
        ids, expected,
        "euler suite: every authored case is discovered"
    );
    // An unbound `ℯ` refuses as an ordinary identifier, in every locale pack.
    for case in &loaded.cases {
        if case.id.ends_with("-unbound/main.fab") {
            assert_eq!(
                case.target.reject_tokens,
                [radix::module::diagnostics::DiagnosticId::UnknownIdentifier.code()],
                "{}: unbound ℯ reports the ordinary unknown identifier",
                case.id
            );
        }
    }

    let path = root.join("reference/operator-group/math-atom");
    assert!(
        path.join("corpus.toml").is_file(),
        "math-atom suite: manifest"
    );
    let loaded = super::load_suite(&path, "clif-jit")
        .unwrap_or_else(|error| panic!("math-atom suite: {error}"));
    let ids: Vec<_> = loaded.cases.iter().map(|case| case.id.as_str()).collect();
    assert_eq!(
        ids,
        ["math-atom.fab"],
        "math-atom suite: exactly the exemplar"
    );

    // A nested suite manifest must not hide the exemplar from the parent
    // reference walk: `faber corpus corpus/reference` still runs it.
    let mut walked = Vec::new();
    super::find_cases(&root.join("reference"), &mut walked)
        .unwrap_or_else(|error| panic!("reference walk: {error}"));
    assert!(
        walked
            .iter()
            .any(|path| path.ends_with("operator-group/math-atom/math-atom.fab")),
        "reference walk still discovers the math-atom exemplar"
    );
}

#[test]
fn lockstep_carried_reduction_exemplar_directories_are_their_own_suites() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    for locale in ["en", "la"] {
        let name = format!("reducta-carry-range-lockstep-{locale}");
        let dir = root.join("concept").join(&name);
        assert!(
            dir.join("corpus.toml").is_file(),
            "{locale}: the exemplar directory is its own suite root"
        );
        let loaded = super::load_suite(&dir, "clif-jit")
            .unwrap_or_else(|error| panic!("{locale} exemplar suite: {error}"));
        assert_eq!(loaded.cases.len(), 1, "{locale}: exactly the exemplar");
        let case = &loaded.cases[0];
        let source = format!("{name}.fab");
        assert_eq!(case.id, source);
        assert!(
            case.input.ends_with(source.as_str()),
            "{locale}: the case input is the exemplar file, not its directory: {}",
            case.input.display()
        );
        assert!(matches!(case.target.outcome, Outcome::Pass));
        let expect = case
            .expect
            .as_ref()
            .expect("the exemplar declares its [case.expect]");
        assert!(
            expect.check_only,
            "{locale}: the declaration-only exemplar lowers instead of running"
        );
    }
    // A nested suite manifest must not hide either exemplar from the parent reference walk.
    let mut walked = Vec::new();
    super::find_cases(&root, &mut walked).unwrap_or_else(|error| panic!("reference walk: {error}"));
    for locale in ["en", "la"] {
        let name = format!("reducta-carry-range-lockstep-{locale}");
        let file = format!("concept/{name}/{name}.fab");
        assert!(
            walked.iter().any(|path| path.ends_with(&file)),
            "reference walk still discovers {file}"
        );
    }
}

#[test]
fn vector_exemplar_directory_is_its_own_suite() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let dir = root.join("exemplum/vector");
    assert!(
        dir.join("corpus.toml").is_file(),
        "the exemplar directory is its own suite root"
    );
    let loaded = super::load_suite(&dir, "clif-jit")
        .unwrap_or_else(|error| panic!("vector exemplar suite: {error}"));
    let ids: Vec<&str> = loaded.cases.iter().map(|case| case.id.as_str()).collect();
    assert_eq!(
        ids,
        ["copy-on-assign.fab", "lanes-main.fab", "swizzle-main.fab"],
        "exactly the three vector exempla, in name order"
    );
    for case in &loaded.cases {
        assert!(
            case.input.is_file() && case.input.extension().is_some_and(|ext| ext == "fab"),
            "the case input is the exemplar file, not its directory: {}",
            case.input.display()
        );
        assert!(matches!(case.target.outcome, Outcome::Pass));
    }
    // A nested suite manifest must not hide the vector exempla from the parent reference walk.
    let mut walked = Vec::new();
    super::find_cases(&root, &mut walked).unwrap_or_else(|error| panic!("reference walk: {error}"));
    for file in [
        "exemplum/vector/copy-on-assign.fab",
        "exemplum/vector/lanes-main.fab",
        "exemplum/vector/swizzle-main.fab",
    ] {
        assert!(
            walked.iter().any(|path| path.ends_with(file)),
            "reference walk still discovers {file}"
        );
    }
}

#[test]
fn case_and_operator_group_directories_are_their_own_suites() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    // A nested suite manifest must not hide either cluster from the parent reference walk.
    let mut walked = Vec::new();
    super::find_cases(&root, &mut walked).unwrap_or_else(|error| panic!("reference walk: {error}"));
    for name in ["case", "operator-group"] {
        let dir = root.join(name);
        assert!(
            dir.join("corpus.toml").is_file(),
            "{name}: the cluster directory is its own suite root"
        );
        let loaded = super::load_suite(&dir, "clif-jit")
            .unwrap_or_else(|error| panic!("{name} suite: {error}"));
        assert!(!loaded.cases.is_empty(), "{name}: discovers its exempla");
        for case in &loaded.cases {
            assert!(
                case.input.is_file() && case.input.extension().is_some_and(|ext| ext == "fab"),
                "{name}: the case input is the exemplar file, not its directory: {}",
                case.input.display()
            );
            assert!(
                case.id.ends_with(".fab"),
                "{name}: the case id names the exemplar file: {}",
                case.id
            );
        }
        // The cluster suite runs exactly the exempla the parent reference walk runs, so the
        // two commands judge the same programs.
        let mut walked_here: Vec<_> = walked
            .iter()
            .filter(|path| path.starts_with(&dir))
            .cloned()
            .collect();
        walked_here.sort();
        let mut discovered: Vec<_> = loaded.cases.iter().map(|case| case.input.clone()).collect();
        discovered.sort();
        assert_eq!(
            discovered, walked_here,
            "{name} suite: exactly the exempla the reference walk discovers"
        );
    }
}

#[test]
fn lazy_cursor_suite_discovers_generator_cases() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let suite = super::load_suite(&root.join("lazy-cursor"), "clif-jit")
        .unwrap_or_else(|error| panic!("lazy-cursor suite: {error}"));
    for name in [
        "generator-consuming-a-generator-through-two-levels-stays-lazy",
        "generator-consuming-a-generator-twice-interleaves",
        "direct-text-generator-call-prints-and-converts-quoted-elements",
        "direct-empty-generator-call-prints-an-empty-list",
        "generator-consuming-an-infinite-generator-stays-lazy",
    ] {
        let id = format!("{name}/main.fab");
        assert!(suite.cases.iter().any(|case| case.id == id), "missing {id}");
    }
    let mut walked = Vec::new();
    super::find_cases(&root, &mut walked).unwrap_or_else(|error| panic!("behavior walk: {error}"));
    assert!(walked.iter().any(|path| {
        path.ends_with("lazy-cursor/generator-consuming-a-generator-twice-interleaves/main.fab")
    }));
}

#[test]
fn behavior_and_reference_suites_load_every_case_manifest() {
    // The load phase of `faber corpus <suite> --target clif-jit` parses every case header
    // before any case is judged, and a `[case.expect]` table refuses unknown keys, so one
    // misspelled reject oracle (a `diagnostics` key nested where the header's top level
    // carries it) fails the whole suite run. Loading both suites proves every manifest in
    // the tree still parses.
    for name in ["behavior", "reference"] {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus")
            .join(name);
        let loaded = super::load_suite(&root, "clif-jit")
            .unwrap_or_else(|error| panic!("{name} suite: {error}"));
        assert!(!loaded.cases.is_empty(), "{name}: discovers its cases");
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let loaded = super::load_suite(&root, "clif-jit")
        .unwrap_or_else(|error| panic!("behavior suite: {error}"));
    for id in [
        "async-await/nested-failable-promise-until-carrier/main.fab",
        "typecheck/stored-failable-async-future-until-carrier/main.fab",
        "typecheck/stored-failable-async-future-call-runtime/main.fab",
    ] {
        let case = loaded
            .cases
            .iter()
            .find(|case| case.id == id)
            .unwrap_or_else(|| panic!("behavior suite lost {id}"));
        assert!(case.target.reject_tokens.is_empty(), "{id} still rejects");
    }
    // The reject oracles the async cases pin stay live: each header's `diagnostics` key
    // reaches the case's target expectation as the tokens the run must be refused with.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior");
    let loaded = super::load_suite(&root, "clif-jit")
        .unwrap_or_else(|error| panic!("behavior suite: {error}"));
    for (id, token) in [
        (
            "async-await/rejects-await-directed-failable-promise-until-carrier/main.fab",
            "E1829",
        ),
        (
            "async-await/rejects-stored-failable-async-callable-value/main.fab",
            "E1829",
        ),
        (
            "figendum/rejects-await-directed-failable-promise-until-carrier/main.fab",
            "E1829",
        ),
        (
            "typecheck/rejects-conditionally-consumed-failable-promise/main.fab",
            "E1820",
        ),
        (
            "typecheck/rejects-discarded-failable-promise/main.fab",
            "E1820",
        ),
        (
            "typecheck/rejects-hole-failable-promise-parameter/main.fab",
            "E1820",
        ),
        ("typecheck/rejects-hole-failable-promise/main.fab", "E1820"),
        (
            "typecheck/rejects-unused-deferred-failable-promise/main.fab",
            "E1820",
        ),
        (
            "typecheck/rejects-unused-failable-promise-parameter/main.fab",
            "E1820",
        ),
        (
            "typecheck/rejects-unused-failable-promise/main.fab",
            "E1820",
        ),
    ] {
        let pinned = loaded
            .cases
            .iter()
            .find(|case| case.id == id)
            .unwrap_or_else(|| panic!("behavior suite lost {id}"));
        assert_eq!(
            pinned.target.reject_tokens,
            [token],
            "{id}: the header's reject oracle is pinned"
        );
    }
}

/// A minimal suite directory — `corpus.toml` with no `[targets]` tables plus one
/// single-file case — for `load_suite` probes. Returns the tempdir holding it.
fn targetless_suite(manifest_extra: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let cases = dir.path().join("cases");
    fs::create_dir_all(&cases).expect("case directory");
    fs::write(
        dir.path().join("corpus.toml"),
        format!("version = 1\ncases_dir = \"cases\"\n{manifest_extra}"),
    )
    .expect("write suite manifest");
    fs::write(cases.join("probe.fab"), "main {\n}\n").expect("write case");
    dir
}

#[test]
fn a_suite_without_target_tables_serves_every_standard_target() {
    // Targets are invocation-scoped: `python` resolves without a `[targets.python]`
    // table, through the harness default recipe.
    let suite = targetless_suite("");
    let loaded = super::load_suite(suite.path(), "python")
        .unwrap_or_else(|error| panic!("python resolves by default: {error}"));
    let recipe = loaded.recipe.expect("python is recipe-driven");
    assert_eq!(recipe.emit.as_deref(), Some("python"));
    assert_eq!(recipe.extension.as_deref(), Some("py"));
    assert_eq!(loaded.cases.len(), 1);
    assert_eq!(loaded.cases[0].id, "probe.fab");

    // The built-in executors stay recipe-less.
    let loaded = super::load_suite(suite.path(), "interpreter")
        .unwrap_or_else(|error| panic!("runner always loads: {error}"));
    assert!(loaded.recipe.is_none());

    // A name with neither a suite table nor a harness default is still usage.
    let Err(error) = super::load_suite(suite.path(), "native") else {
        panic!("non-standard target refused");
    };
    assert_eq!(error.status, super::exit_status::USAGE);
}

#[test]
fn a_suite_target_table_overrides_the_harness_default_whole() {
    // The suite's `[targets.go]` wins outright: its commands run, and the
    // default's go.mod staging does not leak in.
    let suite = targetless_suite(
        "\n[targets.go]\nemit = \"go\"\nextension = \"go\"\nbuild = [\"true\"]\nrun = [\"true\"]\n",
    );
    let loaded = super::load_suite(suite.path(), "go")
        .unwrap_or_else(|error| panic!("suite table loads: {error}"));
    let recipe = loaded.recipe.expect("go recipe");
    assert_eq!(recipe.build, ["true".to_owned()]);
    assert_eq!(recipe.run, ["true".to_owned()]);
    assert!(
        recipe.files.is_empty(),
        "no default file merged over the table"
    );
}

const SMOKE_MANIFEST: &str = "[package]\nname = \"smoke\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
                              [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
                              [build]\ntarget = \"rust\"\nkind = \"bin\"\n";

fn write_package(dir: &Path) {
    fs::create_dir_all(dir.join("src")).expect("package dirs");
    fs::write(dir.join("faber.toml"), SMOKE_MANIFEST).expect("manifest");
    fs::write(dir.join("src").join("main.fab"), "incipit {\n}\n").expect("entry");
}

#[test]
fn suite_cases_default_to_their_oracle_and_reject_retired_shared_results() {
    let dir = tempfile::tempdir().expect("suite");
    fs::write(dir.path().join("a.fab"), "main {}\n").expect("case");
    fs::write(
        dir.path().join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\n",
    )
    .expect("manifest");
    for target in ["python"] {
        let suite = super::load_suite(dir.path(), target).unwrap_or_else(|error| panic!("{error}"));
        assert!(matches!(suite.cases[0].target.outcome, Outcome::Pass));
        assert!(suite.cases[0].expect.is_some());
    }
    // The retired key is rejected as configuration, not read as a path.
    fs::write(
        dir.path().join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\nknown_results = \"missing.json\"\n",
    )
    .expect("obsolete manifest");
    let error = super::load_suite(dir.path(), "python")
        .err()
        .expect("retired key rejected");
    let message = error.message;
    assert!(message.contains("known_results"), "{message}");
}

#[test]
fn a_listed_case_replaces_discovery() {
    let dir = tempfile::tempdir().expect("tempdir");
    let suite = dir.path().join("simulations");
    write_package(&suite.join("flood"));
    write_package(&suite.join("flood").join("smoke"));
    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\ncases = [\"flood/smoke\"]\n",
    )
    .expect("suite");
    let loaded = super::load_suite(&suite, "interpreter")
        .map_err(|error| error.message)
        .expect("loads");
    let ids: Vec<&str> = loaded.cases.iter().map(|case| case.id.as_str()).collect();
    assert_eq!(ids, ["flood/smoke"]);
    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\ncases = [\"flood/missing\"]\n",
    )
    .expect("suite");
    assert!(super::load_suite(&suite, "interpreter").is_err());
}

#[test]
fn a_header_category_counts_only_where_the_suite_declares_domains() {
    let dir = tempfile::tempdir().expect("tempdir");
    let suite = dir.path().join("reference");
    fs::create_dir_all(&suite).expect("suite dir");
    fs::write(
        suite.join("add.fab"),
        "+++ toml\ncategory = \"arithmetic\"\n\n+++ faber\nincipit {\n}\n",
    )
    .expect("case");
    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\n",
    )
    .expect("suite");
    let plain = super::load_suite(&suite, "interpreter")
        .map_err(|error| error.message)
        .expect("frontmatter is ignored without domains");
    assert_eq!(plain.cases[0].category, None);
    fs::write(
        suite.join("corpus.toml"),
        "version = 1\ncases_dir = \".\"\n\n[domains]\nnumerics = [\"arithmetic\"]\n",
    )
    .expect("suite");
    let tagged = super::load_suite(&suite, "interpreter")
        .map_err(|error| error.message)
        .expect("frontmatter category is the case category");
    assert_eq!(tagged.cases[0].category.as_deref(), Some("arithmetic"));
    assert_eq!(tagged.cases[0].domain.as_deref(), Some("numerics"));
}

#[test]
fn flat_diagnostic_tokens_match_flat_and_bridged_output_and_classify_refusals() {
    use radix::module::diagnostics::DiagnosticId;

    let unknown = DiagnosticId::UnknownIdentifier.code();
    assert!(super::diagnostics_contain_token(
        &format!("error[{unknown}]: main.fab:0"),
        unknown
    ));
    let former_tag = "SEM001:unknown_identifier";
    let legacy_output = "error[SEM001:unknown_identifier]: main.fab:0";
    // The compiler bridge is gone. A literal legacy oracle can still match its own
    // spelling, but a legacy diagnostic must not stand in for a different flat code.
    assert!(super::diagnostics_contain_token(legacy_output, former_tag));
    assert!(!super::diagnostics_contain_token(legacy_output, unknown));
    assert!(!super::diagnostics_contain_token(
        "error[SEM002:unknown_type]: main.fab:0",
        unknown
    ));

    let import_bound = DiagnosticId::ImportTargetBound.code();
    assert!(super::diagnostic_tokens_match(import_bound, import_bound));
    assert!(!super::diagnostic_tokens_match(
        import_bound,
        "SEM017:import_target_bound"
    ));
    assert!(!super::diagnostic_tokens_match(import_bound, former_tag));

    let shadow = DiagnosticId::ConversionRegistryBuiltinShadow.code();
    let tokens = [shadow.to_owned()];
    assert_eq!(
        super::judge_reject_diagnostic_tokens(&tokens, false, &format!("error[{shadow}]")),
        Some((
            "refused",
            Some(shadow.to_owned()),
            Some(super::RefusalClass::Designed)
        ))
    );
    assert_eq!(
        super::judge_reject_diagnostic_tokens(&tokens, false, &format!("error[{unknown}]")),
        Some((
            "fail",
            Some(format!("reject diagnostic token(s) missing: {shadow}")),
            None
        ))
    );

    let not_yet = DiagnosticId::RustMutablePayloadBindingNotBuilt.code();
    assert_eq!(
        super::named_capability_refusal(&format!("error[{not_yet}]: main.fab:0")),
        Some((not_yet.to_owned(), super::RefusalClass::NotYet))
    );
    let codegen_not_yet = DiagnosticId::CodegenUnsupportedNotYet.code();
    assert_eq!(
        super::named_capability_refusal(&format!("error[{codegen_not_yet}]: main.fab:0")),
        Some((codegen_not_yet.to_owned(), super::RefusalClass::NotYet))
    );
    let never = DiagnosticId::TargetNotInThisBuild.code();
    assert_eq!(
        super::named_capability_refusal(&format!("error[{never}]: main.fab:0")),
        Some((never.to_owned(), super::RefusalClass::Never))
    );
    assert_eq!(
        super::named_capability_refusal(&format!("error[{unknown}]: main.fab:0")),
        None
    );
}
