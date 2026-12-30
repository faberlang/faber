use super::*;

#[test]
fn failed_tests_are_folded_into_a_successful_program_verdict() {
    let mut row = json!({"status": "pass"});
    fold(
        &mut row,
        Ok(TestRun {
            passed: 1,
            failed: 1,
            skipped: 0,
            blocked: 0,
            first_failure: Some("test \"failure\": assertion failed".into()),
            argv: vec!["faber".into()],
        }),
    );
    assert_eq!(row["status"], "fail");
    assert_eq!(row["tests"]["status"], "failed");
    assert_eq!(row["tests"]["executed"], 2);
    assert_eq!(row["tests"]["passed"], 1);
    assert_eq!(row["tests"]["failed"], 1);
    assert!(row["reason"].as_str().unwrap().contains("assertion failed"));
}

#[test]
fn skipped_only_section_records_zero_executed_and_preserves_program_verdict() {
    let mut passing = json!({"status": "pass", "reason": null});
    fold(
        &mut passing,
        Ok(TestRun {
            passed: 0,
            failed: 0,
            skipped: 1,
            blocked: 0,
            first_failure: None,
            argv: vec!["faber".into()],
        }),
    );
    assert_eq!(passing["status"], "pass");
    assert!(passing["reason"].is_null());
    assert_eq!(passing["tests"]["status"], "skipped");
    assert_eq!(passing["tests"]["executed"], 0);
    assert_eq!(passing["tests"]["passed"], 0);
    assert_eq!(passing["tests"]["failed"], 0);
    assert_eq!(passing["tests"]["skipped"], 1);
    assert_eq!(passing["tests"]["blocked"], 0);

    let mut failing = json!({"status": "fail", "reason": "exit 1; expected 0"});
    fold(
        &mut failing,
        Ok(TestRun {
            passed: 0,
            failed: 0,
            skipped: 2,
            blocked: 0,
            first_failure: None,
            argv: vec!["faber".into()],
        }),
    );
    assert_eq!(failing["status"], "fail");
    assert_eq!(failing["reason"], "exit 1; expected 0");
    assert_eq!(failing["tests"]["status"], "skipped");
    assert_eq!(failing["tests"]["executed"], 0);
    assert_eq!(failing["tests"]["skipped"], 2);
}

#[test]
fn parse_report_rejects_signal_termination() {
    let stdout = br#"{"success":true,"passed":1,"failed":0,"skipped":0,"blocked":0,"cases":[{"name":"ok","status":"passed"}]}"#;
    let error = parse_report(stdout, b"", None, vec!["faber".into()])
        .err()
        .expect("signal must fail");
    assert!(error.contains("signal"), "{error}");
}

#[cfg(unix)]
fn run_both_runners(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    tag: &str,
) -> (Result<TestRun, String>, Result<TestRun, String>) {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let script = temp.path().join("faber");
    let stdout_file = temp.path().join("stdout.txt");
    let stderr_file = temp.path().join("stderr.txt");
    std::fs::write(&stdout_file, stdout).unwrap();
    std::fs::write(&stderr_file, stderr).unwrap();
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\ncat '{}'\ncat '{}' >&2\nexit {exit_code}\n",
            stdout_file.display(),
            stderr_file.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let case_path = temp.path().join("case.fab");
    std::fs::write(&case_path, "").unwrap();
    let limits = super::super::isolation::ResourceLimits::default();
    let ordinary = run_input(
        &case_path,
        temp.path(),
        std::time::Duration::from_secs(3),
        &script,
        None,
    );
    let isolated = run_isolated_input(
        &case_path,
        temp.path(),
        std::time::Duration::from_secs(3),
        &script,
        None,
        &temp.path().join("work"),
        tag,
        &limits,
    );
    (ordinary, isolated)
}

#[cfg(unix)]
#[test]
fn both_runners_distinguish_all_skipped_and_mixed_reports() {
    let all_skipped = r#"{"success":true,"passed":0,"failed":0,"skipped":2,"blocked":0,"cases":[{"name":"ci1","status":"skipped","reason":"only in ci"},{"name":"ci2","status":"skipped","reason":"only in ci"}]}"#;
    let (ordinary, isolated) = run_both_runners(all_skipped, "", 0, "all-skipped");
    for run in [ordinary, isolated] {
        let mut row = json!({"status": "pass", "reason": null});
        fold(&mut row, run);
        assert_eq!(row["status"], "pass", "{row}");
        assert!(row["reason"].is_null(), "{row}");
        assert_eq!(row["tests"]["status"], "skipped", "{row}");
        assert_eq!(row["tests"]["executed"], 0, "{row}");
        assert_eq!(row["tests"]["skipped"], 2, "{row}");
    }

    let mixed = r#"{"success":true,"passed":1,"failed":0,"skipped":1,"blocked":0,"cases":[{"name":"local","status":"passed"},{"name":"ci","status":"skipped","reason":"only in ci"}]}"#;
    let (ordinary, isolated) = run_both_runners(mixed, "", 0, "mixed");
    for run in [ordinary, isolated] {
        let mut row = json!({"status": "pass", "reason": null});
        fold(&mut row, run);
        assert_eq!(row["status"], "pass", "{row}");
        assert_eq!(row["tests"]["status"], "passed", "{row}");
        assert_eq!(row["tests"]["executed"], 1, "{row}");
        assert_eq!(row["tests"]["passed"], 1, "{row}");
        assert_eq!(row["tests"]["skipped"], 1, "{row}");
    }
}

#[cfg(unix)]
#[test]
fn both_runners_fold_failure_and_blocked_reports() {
    let failed = r#"{"success":false,"passed":1,"failed":1,"skipped":0,"blocked":0,"cases":[{"name":"ok","status":"passed"},{"name":"bad","status":"failed","reason":"assertion failed"}]}"#;
    let (ordinary, isolated) = run_both_runners(failed, "", 1, "failed");
    for run in [ordinary, isolated] {
        let mut row = json!({"status": "pass", "reason": null});
        fold(&mut row, run);
        assert_eq!(row["status"], "fail", "{row}");
        assert_eq!(row["tests"]["status"], "failed", "{row}");
        assert_eq!(row["tests"]["executed"], 2, "{row}");
        assert_eq!(row["tests"]["passed"], 1, "{row}");
        assert_eq!(row["tests"]["failed"], 1, "{row}");
        assert!(
            row["reason"].as_str().unwrap().contains("assertion failed"),
            "{row}"
        );
    }

    let blocked = r#"{"success":false,"passed":0,"failed":0,"skipped":0,"blocked":1,"cases":[{"name":"gpu","status":"blocked","reason":"refused by name"}]}"#;
    let (ordinary, isolated) = run_both_runners(blocked, "", 1, "blocked");
    for run in [ordinary, isolated] {
        let mut row = json!({"status": "fail", "reason": "program mismatch"});
        fold(&mut row, run);
        assert_eq!(row["status"], "fail", "{row}");
        assert_eq!(row["tests"]["status"], "blocked", "{row}");
        assert_eq!(row["tests"]["executed"], 0, "{row}");
        assert_eq!(row["tests"]["blocked"], 1, "{row}");
        let reason = row["reason"].as_str().unwrap();
        assert!(reason.contains("program mismatch"), "{reason}");
        assert!(reason.contains("refused by name"), "{reason}");
    }
}

#[cfg(unix)]
#[test]
fn both_runners_reject_empty_malformed_and_contradictory_reports() {
    let controls = [
        (
            "no-cases",
            r#"{"success":false,"passed":0,"failed":0,"skipped":0,"blocked":0,"cases":[]}"#,
            "",
            0,
            "reported no tests",
        ),
        (
            "invalid-json",
            "not json",
            "compile error here",
            65,
            "tests did not run",
        ),
        ("non-object-json", "[]", "", 0, "expected JSON object"),
        (
            "invalid-count",
            r#"{"passed":"1","failed":0,"skipped":0,"blocked":0,"cases":[{"name":"ok","status":"passed"}]}"#,
            "",
            0,
            "missing or invalid \"passed\" count",
        ),
        (
            "missing-cases",
            r#"{"passed":1,"failed":0,"skipped":0,"blocked":0}"#,
            "",
            0,
            "missing or invalid \"cases\" array",
        ),
        (
            "invalid-case-status",
            r#"{"passed":1,"failed":0,"skipped":0,"blocked":0,"cases":[{"name":"ok","status":"listed"}]}"#,
            "",
            0,
            "invalid case status \"listed\"",
        ),
        (
            "mismatched-case-counts",
            r#"{"passed":1,"failed":0,"skipped":0,"blocked":0,"cases":[]}"#,
            "",
            0,
            "do not match summary",
        ),
        (
            "contradictory-success-flag",
            r#"{"success":true,"passed":0,"failed":1,"skipped":0,"blocked":0,"cases":[{"name":"bad","status":"failed","reason":"boom"}]}"#,
            "",
            1,
            "\"success\" is true",
        ),
        (
            "nonzero-without-failure",
            r#"{"success":true,"passed":1,"failed":0,"skipped":0,"blocked":0,"cases":[{"name":"ok","status":"passed"}]}"#,
            "",
            1,
            "exited 1 without reporting a failure",
        ),
        (
            "nonzero-all-skipped",
            r#"{"success":true,"passed":0,"failed":0,"skipped":1,"blocked":0,"cases":[{"name":"ci","status":"skipped","reason":"only in ci"}]}"#,
            "",
            2,
            "exited 2 without reporting a failure",
        ),
        (
            "zero-with-failure",
            r#"{"success":false,"passed":0,"failed":1,"skipped":0,"blocked":0,"cases":[{"name":"bad","status":"failed","reason":"boom"}]}"#,
            "",
            0,
            "exited 0 despite reporting 1 failed, 0 blocked",
        ),
    ];

    for (tag, stdout, stderr, exit_code, expected) in controls {
        let (ordinary, isolated) = run_both_runners(stdout, stderr, exit_code, tag);
        let ordinary_err = ordinary
            .err()
            .unwrap_or_else(|| panic!("{tag}: ordinary must reject"));
        let isolated_err = isolated
            .err()
            .unwrap_or_else(|| panic!("{tag}: isolated must reject"));
        assert!(
            ordinary_err.contains(expected),
            "{tag}: ordinary error was {ordinary_err}"
        );
        assert!(
            isolated_err.contains(expected),
            "{tag}: isolated error was {isolated_err}"
        );
        assert_eq!(ordinary_err, isolated_err, "{tag}: runner errors diverged");
    }
}

#[cfg(unix)]
#[test]
fn unified_test_runner_rejects_each_stream_overflow() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let script = temp.path().join("faber");
    let limits = super::super::isolation::ResourceLimits {
        max_stdout_bytes: 64,
        max_stderr_bytes: 64,
        ..Default::default()
    };
    for stream in ["stdout", "stderr"] {
        let redirection = if stream == "stderr" { " >&2" } else { "" };
        std::fs::write(
            &script,
            format!("#!/bin/sh\nprintf '%0128d'{redirection} 0\n"),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let error = run_isolated_input(
            &temp.path().join("case.fab"),
            temp.path(),
            std::time::Duration::from_secs(3),
            &script,
            None,
            &temp.path().join("work"),
            stream,
            &limits,
        )
        .err()
        .expect("overflow must fail");
        assert!(error.contains(&format!("{stream} overflow")), "{error}");
    }
}
