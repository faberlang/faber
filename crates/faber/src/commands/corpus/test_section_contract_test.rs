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
