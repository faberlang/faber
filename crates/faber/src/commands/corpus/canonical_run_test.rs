use super::{executable, run_member};
use crate::commands::corpus::canonical::Job;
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
        id: "nullable-list-type-test".to_owned(),
        category: None,
        domain: None,
        dir: dir.to_owned(),
        input: dir.join("main.fab"),
        args: Vec::new(),
        stdin: None,
        expect: Some(Expected {
            exit: 0,
            exit_nonzero: false,
            stdout: Some(dir.join("stdout.expected").into()),
            stderr: None,
            stdout_contains: None,
            stderr_contains: None,
            check_only: false,
        }),
        target: toml::from_str("outcome = 'pass'\nphase = 'run'\n").expect("passing run pin"),
        timeout: Duration::from_secs(1),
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
    fs::write(dir.path().join("stdout.expected"), b"false\ntrue\n").expect("golden");
    let case = case(dir.path());
    let job = job(&case);
    let passed = run_member(&job, &binary);
    assert_eq!(passed["status"], "pass");
    assert_eq!(passed["phase"], "run");
    assert_eq!(passed["exit"], 0);
    assert_eq!(passed["timing_ms"]["emit"], 1.0);
    assert_eq!(passed["timing_ms"]["format"], 2.0);

    fs::write(dir.path().join("stdout.expected"), b"false\nfalse\n").expect("wrong golden");
    let failed = run_member(&job, &binary);
    assert_eq!(failed["status"], "fail");
    assert_eq!(failed["reason"], "stdout mismatch");

    let binary = script(dir.path(), "exit 3");
    let failed = run_member(&job, &binary);
    assert_eq!(failed["status"], "fail");
    assert_eq!(failed["exit"], 3);
}

#[cfg(unix)]
#[test]
fn canonical_run_uses_case_arguments_stdin_working_directory_and_stderr() {
    let dir = tempfile::tempdir().expect("case directory");
    let binary = script(
        dir.path(),
        "cat; printf '%s\\n' \"$1\"; cat relative.txt >&2",
    );
    fs::write(dir.path().join("input.txt"), b"input\n").expect("stdin");
    fs::write(dir.path().join("stdout.expected"), b"input\nargument\n").expect("stdout");
    fs::write(dir.path().join("stderr.expected"), b"relative\n").expect("stderr");
    fs::write(dir.path().join("relative.txt"), b"relative\n").expect("relative input");
    let mut case = case(dir.path());
    case.args = vec!["argument".to_owned()];
    case.stdin = Some(dir.path().join("input.txt").into());
    case.expect.as_mut().expect("oracle").stderr = Some(dir.path().join("stderr.expected").into());
    assert_eq!(run_member(&job(&case), &binary)["status"], "pass");

    fs::write(dir.path().join("stderr.expected"), b"wrong\n").expect("wrong stderr");
    assert_eq!(
        run_member(&job(&case), &binary)["reason"],
        "stderr mismatch"
    );
    fs::remove_file(dir.path().join("stdout.expected")).expect("remove golden");
    assert_eq!(run_member(&job(&case), &binary)["status"], "fail");
    case.stdin = Some(dir.path().join("missing.txt").into());
    let failed = run_member(&job(&case), &binary);
    assert_eq!(failed["status"], "fail");
    assert!(failed["exit"].is_null());
}
