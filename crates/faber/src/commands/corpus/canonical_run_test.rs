use super::{executable, run_member};
use crate::commands::corpus::canonical::Job;
use crate::commands::corpus::fixture::Fixture;
use crate::commands::corpus::{Case, Expected};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[test]
fn executable_requires_current_bin_evidence_even_when_an_old_file_exists() {
    let dir = tempfile::tempdir().expect("workspace");
    let binary = dir.path().join("target/debug").join(format!(
        "canonical_case_0000{}",
        std::env::consts::EXE_SUFFIX
    ));
    fs::create_dir_all(binary.parent().expect("binary directory")).expect("create directory");
    fs::write(&binary, b"stale executable").expect("old binary");
    assert!(executable(b"", "canonical_case_0000", dir.path()).is_none());

    let artifact = json!({"reason":"compiler-artifact",
        "target":{"name":"canonical_case_0000","kind":["bin"]},
        "executable":binary,"fresh":true});
    let messages = serde_json::to_vec(&artifact).expect("artifact message");
    assert_eq!(
        executable(&messages, "canonical_case_0000", dir.path()),
        Some(binary.clone())
    );
    assert!(executable(&messages, "canonical_case_0001", dir.path()).is_none());

    for changed in [
        json!({"target":{"name":"canonical_case_0000","kind":["lib"]}}),
        json!({"executable":null}),
        json!({"executable":dir.path().join("elsewhere")}),
    ] {
        let mut message = artifact.clone();
        for (key, value) in changed.as_object().expect("changed fields") {
            message[key] = value.clone();
        }
        let messages = serde_json::to_vec(&message).expect("changed artifact");
        assert!(executable(&messages, "canonical_case_0000", dir.path()).is_none());
    }
    fs::remove_file(binary).expect("remove binary");
    assert!(executable(&messages, "canonical_case_0000", dir.path()).is_none());
}

fn case(dir: &Path) -> Case {
    Case {
        needs_device_only: false,
        implicit_library: false,
        id: "nullable-list-type-test".to_owned(),
        category: None,
        domain: None,
        dir: dir.to_owned(),
        input: dir.join("main.fab"),
        args: Vec::new(),
        file_oracles: Vec::new(),
        stdin: None,
        expect: Some(Expected {
            exit: 0,
            exit_nonzero: false,
            stdout: Some(Fixture::text("false\ntrue\n")),
            stderr: None,
            stdout_contains: None,
            stderr_contains: Vec::new(),
            check_only: false,
        }),
        target: crate::commands::corpus::TargetExpectation {
            phase: Some("run".to_owned()),
            ..crate::commands::corpus::TargetExpectation::pass()
        },
        timeout: Duration::from_secs(1),
        has_tests: false,
        test_only: false,
    }
}

fn job(case: &Case) -> Job<'_> {
    Job {
        index: 0,
        case,
        name: "canonical_case_0000".to_owned(),
        emit_ms: 1.0,
        format_ms: 2.0,
        started: Instant::now(),
    }
}

#[cfg(unix)]
fn script(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let binary = dir.join("program");
    fs::write(&binary, format!("#!/bin/sh\n{body}\n")).expect("write program");
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).expect("executable program");
    binary
}

#[cfg(unix)]
#[test]
fn canonical_run_compares_stdout_and_exit_instead_of_accepting_lint_success() {
    let dir = tempfile::tempdir().expect("case directory");
    let binary = script(dir.path(), "printf 'false\\ntrue\\n'");
    let mut case = case(dir.path());
    let passed = run_member(&job(&case), &binary);
    assert_eq!(passed["status"], "pass");
    assert_eq!(passed["phase"], "run");
    assert_eq!(passed["exit"], 0);
    assert_eq!(passed["timing_ms"]["emit"], 1.0);
    assert_eq!(passed["timing_ms"]["format"], 2.0);

    case.expect.as_mut().expect("oracle").stdout = Some(Fixture::text("false\nfalse\n"));
    let failed = run_member(&job(&case), &binary);
    assert_eq!(failed["status"], "fail");
    assert_eq!(failed["reason"], "stdout mismatch");

    let binary = script(dir.path(), "exit 3");
    let failed = run_member(&job(&case), &binary);
    assert_eq!(failed["status"], "fail");
    assert_eq!(failed["exit"], 3);
}

#[cfg(unix)]
#[test]
fn canonical_run_uses_case_arguments_stdin_working_directory_and_stderr() {
    let temp = tempfile::tempdir().expect("case workspace");
    let case_dir = temp.path().join("case");
    let binary_dir = temp.path().join("bin");
    fs::create_dir_all(&case_dir).expect("create case directory");
    fs::create_dir_all(&binary_dir).expect("create binary directory");
    let binary = script(
        &binary_dir,
        "cat; printf '%s\\n' \"$1\"; cat relative.txt >&2",
    );
    fs::write(case_dir.join("relative.txt"), b"relative\n").expect("relative input");
    let mut case = case(&case_dir);
    case.args = vec!["argument".to_owned()];
    case.stdin = Some(Fixture::text("input\n"));
    let oracle = case.expect.as_mut().expect("oracle");
    oracle.stdout = Some(Fixture::text("input\nargument\n"));
    oracle.stderr = Some(Fixture::text("relative\n"));
    assert_eq!(run_member(&job(&case), &binary)["status"], "pass");

    case.expect.as_mut().expect("oracle").stderr = Some(Fixture::text("wrong\n"));
    assert_eq!(
        run_member(&job(&case), &binary)["reason"],
        "stderr mismatch"
    );
    case.expect.as_mut().expect("oracle").stdout = Some(Fixture::text("input\n"));
    assert_eq!(run_member(&job(&case), &binary)["status"], "fail");
}
