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
    assert_eq!(row["tests"]["passed"], 1);
    assert_eq!(row["tests"]["failed"], 1);
    assert!(row["reason"].as_str().unwrap().contains("assertion failed"));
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
