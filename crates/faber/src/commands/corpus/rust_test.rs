use super::{current_artifact, judge_binary_output, run_binary, stable_executable};
use crate::commands::corpus::fixture::Fixture;
use crate::commands::corpus::{Case, Expected, Outcome, TargetExpectation, judge_reject_tokens};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Output};
use std::time::Duration;

fn known_run_case(_kind: &str, golden: Option<&str>, exit_nonzero: bool) -> Case {
    Case {
        needs_device_only: false,
        implicit_library: false,
        id: "case".to_owned(),
        category: None,
        domain: None,
        dir: PathBuf::new(),
        input: PathBuf::new(),
        args: Vec::new(),
        file_oracles: Vec::new(),
        stdin: None,
        expect: Some(Expected {
            exit: 0,
            exit_nonzero,
            stdout: golden.map(Fixture::text),
            stderr: None,
            stdout_contains: None,
            stderr_contains: Vec::new(),
            check_only: false,
        }),
        target: TargetExpectation {
            outcome: Outcome::Rejects,
            group_declared_noop: false,
            phase: Some("run".to_owned()),
            args: None,
            device_mode: None,
            engine: None,
            threads: None,
            reason: None,
            timeout_secs: None,
            rejects: false,
            reject_tokens: Vec::new(),
            expect: None,
        },
        timeout: Duration::from_secs(super::super::CASE_TIMEOUT_SECS),
        has_tests: false,
        test_only: false,
    }
}

fn ran(code: i32, stdout: &str) -> Output {
    Output {
        status: ExitStatus::from_raw(code << 8),
        stdout: stdout.as_bytes().to_vec(),
        stderr: Vec::new(),
    }
}

#[test]
fn run_timeout_pin_holds_for_a_loop_and_becomes_stale_when_it_finishes() {
    let temp = tempfile::tempdir().expect("temporary timeout executable");
    let program = temp.path().join("program");
    fs::write(&program, "#!/bin/sh\nwhile :; do :; done\n").expect("write loop program");
    let mut permissions = fs::metadata(&program)
        .expect("program metadata")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&program, permissions).expect("make loop executable");

    let mut pinned = known_run_case("timeout", None, false);
    pinned.dir = temp.path().to_path_buf();
    pinned.target.timeout_secs = Some(1);
    pinned.timeout = Duration::from_secs(1);
    let (status, reason, _, exit, run_ms, _) = run_binary(&pinned, &program);
    assert_eq!(status, "fail");
    assert!(reason.expect("timeout reason").contains("timeout"));
    assert_eq!(exit, None);
    assert!(run_ms >= 1_000.0, "run bound elapsed only {run_ms} ms");

    pinned.timeout = Duration::from_secs(super::super::CASE_TIMEOUT_SECS);
    let fast = temp.path().join("fast-program");
    fs::write(&fast, "#!/bin/sh\nexit 0\n").expect("write fast program");
    let mut permissions = fs::metadata(&fast)
        .expect("fast program metadata")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&fast, permissions).expect("make fast executable");
    let (status, reason, _, _, _, _) = run_binary(&pinned, &fast);
    assert_eq!((status, reason), ("pass", None));
}

#[test]
fn run_phase_stdout_mismatch_pin_holds_while_output_differs() {
    let case = known_run_case("", Some("one\ntwo\n"), false);
    assert_eq!(
        judge_binary_output(&case, &ran(0, "one\n")),
        ("fail", Some("stdout mismatch".to_owned()), None)
    );
    assert_eq!(
        judge_binary_output(&case, &ran(0, "one\ntwo\n")),
        ("pass", None, None)
    );
    let (status, reason, _) = judge_binary_output(&case, &ran(3, "one\ntwo\n"));
    assert_eq!(status, "fail");
    assert!(reason.expect("exit mismatch").contains("exit mismatch"));
}

#[test]
fn nonzero_run_pins_use_target_stderr_fragment_not_runner_golden() {
    let temp = tempfile::tempdir().expect("temporary trap executable");
    let program = temp.path().join("program");
    fs::write(
        &program,
        "#!/bin/sh\nprintf 'before\\n'\nprintf 'panic: decimal conversion out of range\\n' >&2\nexit 2\n",
    )
    .expect("write trap executable");
    let mut permissions = fs::metadata(&program)
        .expect("program metadata")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&program, permissions).expect("make trap executable");

    let mut trap_case = known_run_case("diagnostic", Some("before\n"), false);
    trap_case.dir = temp.path().to_path_buf();
    trap_case.target.outcome = Outcome::Pass;
    trap_case.target.phase = None;
    trap_case.expect = Some(Expected {
        exit: 2,
        exit_nonzero: false,
        stdout: Some(Fixture::text("before\n")),
        stderr: Some(Fixture::text("error: runner trap\n")),
        stdout_contains: None,
        stderr_contains: vec!["decimal conversion out of range".to_owned()],
        check_only: false,
    });

    let (status, reason, _, exit, _, _) = run_binary(&trap_case, &program);
    assert_eq!(status, "pass");
    assert_eq!(reason, None);
    assert_eq!(exit, Some(2));

    // `exit_nonzero` alone is the same oracle: the reference stderr wording stays unjudged while
    // the declared fragment, not the golden, pins the failure.
    let mut any_failure = known_run_case("diagnostic", Some("before\n"), false);
    any_failure.dir = temp.path().to_path_buf();
    any_failure.target.outcome = Outcome::Pass;
    any_failure.target.phase = None;
    any_failure.expect = Some(Expected {
        exit: 0,
        exit_nonzero: true,
        stdout: Some(Fixture::text("before\n")),
        stderr: Some(Fixture::text("error: runner trap\n")),
        stdout_contains: None,
        stderr_contains: vec!["decimal conversion out of range".to_owned()],
        check_only: false,
    });
    let (status, reason, _, _, _, _) = run_binary(&any_failure, &program);
    assert_eq!(status, "pass");
    assert_eq!(reason, None);
}

#[test]
fn run_phase_nonzero_exit_pin_holds_while_the_program_fails() {
    let pinned = known_run_case("nonzero-exit", None, true);
    assert_eq!(
        judge_binary_output(&pinned, &ran(2, "")),
        ("pass", None, None)
    );
    let (status, reason, _) = judge_binary_output(&pinned, &ran(0, ""));
    assert_eq!(status, "fail");
    assert!(reason.expect("reason").contains("exit mismatch"));
}

#[test]
fn run_phase_exit_mismatch_pin_holds_while_the_exit_status_is_wrong() {
    let mut case = known_run_case("", Some("one\n"), false);
    case.expect.as_mut().expect("oracle").exit = 3;
    let (status, reason, _) = judge_binary_output(&case, &ran(0, "one\n"));
    assert_eq!(status, "fail");
    assert!(reason.expect("wrong exit").contains("exit mismatch"));
    assert_eq!(
        judge_binary_output(&case, &ran(3, "one\n")),
        ("pass", None, None)
    );
    assert_eq!(
        judge_binary_output(&case, &ran(3, "two\n")),
        ("fail", Some("stdout mismatch".to_owned()), None)
    );
}

#[test]
fn run_phase_exit_mismatch_pin_rejects_missing_required_stderr_fragment() {
    let mut pinned = known_run_case("exit-mismatch", Some("one\n"), false);
    let expected = pinned.expect.as_mut().expect("expectation");
    expected.exit = 3;
    expected.stderr_contains = vec!["required diagnostic".to_owned()];

    let (status, reason, _) = judge_binary_output(&pinned, &ran(3, "one\n"));
    assert_eq!(status, "fail");
    assert!(
        reason
            .expect("reason")
            .contains("stderr diagnostic mismatch")
    );
}

#[test]
fn header_diagnostics_reject_judges_the_emit_child_like_the_external_lanes() {
    // The derived expectation for a header `diagnostics` oracle (see
    // `resolve_case`) carries phase `run` with the reject tokens; on this
    // lane the refusal fires in the emit child, so the tokens are judged
    // there — before the phase check — exactly as `external::judge_phase`
    // judges them.
    let mut rejected = known_run_case("diagnostic", None, false);
    rejected.target.rejects = true;
    rejected.target.reject_tokens = vec!["SEM007:constant_cycle".to_owned()];

    let refused = Output {
        status: ExitStatus::from_raw(65 << 8),
        stdout: Vec::new(),
        stderr: b"error[SEM007:constant_cycle] analysis ...".to_vec(),
    };
    assert_eq!(
        judge_reject_tokens(&rejected, &refused),
        Some((
            "refused",
            Some("SEM007:constant_cycle".to_owned()),
            Some(super::super::RefusalClass::Designed)
        ))
    );

    // Tokens split across the two streams are still one refusal.
    let split = Output {
        status: refused.status,
        stdout: b"error[SEM007:constant_cycle]".to_vec(),
        stderr: Vec::new(),
    };
    assert_eq!(
        judge_reject_tokens(&rejected, &split),
        Some((
            "refused",
            Some("SEM007:constant_cycle".to_owned()),
            Some(super::super::RefusalClass::Designed)
        ))
    );

    // An emit that succeeds is an unexpected pass for a reject oracle.
    let passed = Output {
        status: ExitStatus::from_raw(0),
        stdout: b"fn main() {}".to_vec(),
        stderr: Vec::new(),
    };
    let Some((status, reason, _)) = judge_reject_tokens(&rejected, &passed) else {
        panic!("a reject oracle always judges");
    };
    assert_eq!(status, "fail");
    assert!(
        reason
            .expect("reason")
            .contains("diagnostics oracle expected a rejection, but compilation succeeded")
    );

    // A refusal without the pinned token fails the case by name.
    let other = Output {
        status: refused.status,
        stdout: Vec::new(),
        stderr: b"error[SEM009:other_issue] analysis ...".to_vec(),
    };
    let Some((status, reason, _)) = judge_reject_tokens(&rejected, &other) else {
        panic!("a reject oracle always judges");
    };
    assert_eq!(status, "fail");
    assert!(
        reason
            .expect("reason")
            .contains("reject diagnostic token(s) missing")
    );
}

#[test]
fn header_diagnostics_reject_matches_flat_code_in_an_in_process_diagnostic() {
    let mut rejected = known_run_case("diagnostic", None, false);
    rejected.target.rejects = true;
    let id = radix::module::diagnostics::DiagnosticId::UnknownLibraryModule;
    rejected.target.reject_tokens = vec![id.code().to_owned()];

    let diagnostic = radix::Diagnostic::from_id(id, "cycle detected");
    let diagnostic_identity = diagnostic.lookup_key().expect("diagnostic lookup key");
    assert_eq!(
        super::super::judge_reject_diagnostics(&rejected, false, &diagnostic_identity, "",),
        Some((
            "refused",
            Some(id.code().to_owned()),
            Some(super::super::RefusalClass::Designed)
        ))
    );

    let different = radix::Diagnostic::error("other refusal")
        .with_code("SEM009")
        .with_arg("issue", "other_issue");
    let different_identity = different.lookup_key().expect("diagnostic lookup key");
    let (status, reason, _) =
        super::super::judge_reject_diagnostics(&rejected, false, &different_identity, "")
            .expect("header oracle always judges");
    assert_eq!(status, "fail");
    assert!(reason.is_some());
}

#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn cargo_failure_keeps_successful_member_runnable_with_relocated_target_dir() {
    let temp = tempfile::tempdir().expect("temporary cargo workspace");
    let workspace = temp.path().join("workspace");
    let target_dir = temp.path().join("cargo-target");
    fs::create_dir_all(&workspace).expect("create workspace");
    fs::write(
        workspace.join("Cargo.toml"),
        "[workspace]\nmembers = [\"case_pass\", \"case_compile_error\"]\nresolver = \"2\"\n",
    )
    .expect("write workspace manifest");
    for name in ["case_pass", "case_compile_error"] {
        let member = workspace.join(name);
        fs::create_dir_all(member.join("src")).expect("create member");
        fs::write(
            member.join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        )
        .expect("write member manifest");
    }
    fs::write(
        workspace.join("case_pass/src/main.rs"),
        "fn main() { println!(\"pass\"); }\n",
    )
    .expect("write passing case");
    fs::write(
        workspace.join("case_compile_error/src/main.rs"),
        "fn main() { deliberately_missing(); }\n",
    )
    .expect("write compile-failing case");

    let output = Command::new("cargo")
        .args([
            "build",
            "--workspace",
            "--keep-going",
            "--jobs",
            "2",
            "--message-format=json",
            "--manifest-path",
        ])
        .arg(workspace.join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", &target_dir)
        .current_dir(&workspace)
        .output()
        .expect("run cargo build");
    assert!(!output.status.success(), "one workspace member must fail");

    let messages = super::parse_cargo_messages(&output.stdout);
    assert_eq!(messages.finished, Some(false));
    assert!(
        messages
            .errors
            .iter()
            .any(|(name, _)| name == "case_compile_error")
    );
    assert!(current_artifact(&messages, "case_compile_error").is_none());
    let passing = current_artifact(&messages, "case_pass")
        .expect("successful member must have a current artifact");
    assert!(
        !passing
            .executable
            .starts_with(workspace.join("target/debug")),
        "the test must exercise Cargo's relocated target directory"
    );
    let run = Command::new(&passing.executable)
        .output()
        .expect("run successful case binary");
    assert!(run.status.success());
    assert_eq!(run.stdout, b"pass\n");
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn workspace_build_timeout_is_one_leg_level_report() {
    use std::process::{Command, Stdio};
    use std::time::Instant;

    let cap = Duration::from_millis(50);
    let started = Instant::now();
    let error = crate::commands::corpus::run_bounded(
        Command::new("sh").args(["-c", "sleep 2"]),
        Stdio::null(),
        cap,
    )
    .expect_err("the deliberately short build cap should fire");
    assert!(error.is_timeout());

    let report = super::build_timeout_report(started.elapsed(), cap, 4);
    assert_eq!(report["type"], "summary");
    assert_eq!(report["target"], "rust");
    assert_eq!(report["status"], "timeout");
    assert_eq!(report["cases"], 4);
    assert_eq!(report["timeout"]["cap_ms"], 50.0);
    let message = report["timeout"]["message"]
        .as_str()
        .expect("leg timeout message");
    assert!(message.contains("Rust corpus leg timed out"));
    assert!(message.contains("elapsed "));
    assert!(message.contains("cap 0.050s"));
    assert!(report.get("case").is_none(), "timeout must not name a case");
}

#[test]
fn stable_binary_is_reused_until_candidate_bytes_change() {
    let temp = tempfile::tempdir().expect("temporary executable directory");
    let candidate = temp.path().join("candidate");
    let stable = temp.path().join("executables/stable");
    fs::write(&candidate, b"first binary").expect("write candidate");

    assert_eq!(
        stable_executable(&candidate, &stable, false).expect("install stable binary"),
        "installed"
    );
    let original = fs::metadata(&stable).expect("stable binary metadata");
    assert_eq!(
        stable_executable(&candidate, &stable, true).expect("reuse fresh artifact"),
        "reused"
    );
    fs::write(&candidate, b"first binary").expect("rewrite same candidate bytes");
    assert_eq!(
        stable_executable(&candidate, &stable, false).expect("compare rebuilt artifact"),
        "identical"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            fs::metadata(&stable)
                .expect("unchanged stable binary")
                .ino(),
            original.ino(),
            "equal candidate bytes must not replace the stable executable"
        );
    }

    fs::write(&candidate, b"second binary").expect("change candidate bytes");
    assert_eq!(
        stable_executable(&candidate, &stable, false).expect("update stable binary"),
        "updated"
    );
    assert_eq!(
        fs::read(&stable).expect("read stable binary"),
        b"second binary"
    );
    assert_eq!(
        stable_executable(&candidate, &stable, true).expect("reuse updated artifact"),
        "reused"
    );
}

#[test]
fn run_binary_carries_a_designed_reject_class_out_of_the_judge() {
    let temp = tempfile::tempdir().expect("temporary reject executable");
    let program = temp.path().join("program");
    fs::write(
        &program,
        "#!/bin/sh\nprintf 'error[SEM005:x] analysis\\n' >&2\nexit 65\n",
    )
    .expect("write reject executable");
    let mut permissions = fs::metadata(&program)
        .expect("reject program metadata")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&program, permissions).expect("make reject executable");

    let mut case = known_run_case("diagnostic", None, false);
    case.dir = temp.path().to_path_buf();
    case.target.reject_tokens = vec!["SEM005:x".to_owned()];

    let (status, reason, refusal, exit, _, _) = run_binary(&case, &program);
    assert_eq!(status, "refused");
    assert_eq!(reason.as_deref(), Some("SEM005:x"));
    assert_eq!(refusal, Some(super::super::RefusalClass::Designed));
    assert_eq!(exit, Some(65));
}
