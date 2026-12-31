//! Focused tests for shared test result accounting, JSON/text snapshots, and adapter parity.

use crate::test_report::{
    RunMetadata, emit_text_report, json_census_value, json_report_value, record_case_results,
    result_is_failure, result_key,
};
use proba::{CaseOutcome, CaseResult, ProbaReport, format_summary};
use std::path::Path;

fn case_result(
    unit: &str,
    suite: &str,
    name: &str,
    outcome: CaseOutcome,
    stdout: &[&str],
    stderr: &[&str],
) -> CaseResult {
    CaseResult {
        unit_path: unit.into(),
        name: name.to_owned(),
        suite_path: suite.to_owned(),
        outcome,
        stdout: stdout.iter().map(|s| (*s).to_owned()).collect(),
        stderr: stderr.iter().map(|s| (*s).to_owned()).collect(),
    }
}

fn capture_text(
    report: &ProbaReport,
    nocapture: bool,
    metadata: &RunMetadata,
    list: bool,
) -> (Vec<String>, Vec<String>, Vec<(&'static str, String)>) {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let combined = std::cell::RefCell::new(Vec::new());
    emit_text_report(
        report,
        nocapture,
        metadata,
        list,
        |line| {
            stdout.push(line.to_owned());
            combined.borrow_mut().push(("out", line.to_owned()));
        },
        |line| {
            stderr.push(line.to_owned());
            combined.borrow_mut().push(("err", line.to_owned()));
        },
    );
    (stdout, stderr, combined.into_inner())
}

fn roundtrip_json(report: &ProbaReport, metadata: &RunMetadata, list: bool) -> serde_json::Value {
    let text = serde_json::to_string_pretty(&json_report_value(report, metadata, list))
        .expect("serialize test report");
    serde_json::from_str(&text).expect("parse serialized test report")
}

#[test]
fn record_case_results_stamps_paths_records_durations_and_tracks_fail_fast() {
    let mut report = ProbaReport::default();
    let mut metadata = RunMetadata::default();

    let passed_batch = ProbaReport {
        results: vec![case_result(
            "ignored.proba",
            "math",
            "adds",
            CaseOutcome::Passed,
            &[],
            &[],
        )],
    };
    assert!(!record_case_results(
        &mut report,
        &mut metadata,
        passed_batch,
        Path::new("src/math.proba"),
        12,
    ));
    assert_eq!(report.results[0].unit_path, Path::new("src/math.proba"));
    let key = result_key(&report.results[0]);
    assert_eq!(key, "src/math.proba::math/adds");
    assert_eq!(metadata.duration_ms(&key), 12);
    assert_eq!(metadata.duration_ms("src/missing.proba::none"), 0);

    // Equal display key overwrites earlier duration; skip does not trigger fail-fast.
    let skip_batch = ProbaReport {
        results: vec![case_result(
            "ignored.proba",
            "math",
            "adds",
            CaseOutcome::Skipped {
                reason: "later".to_owned(),
            },
            &[],
            &[],
        )],
    };
    assert!(!record_case_results(
        &mut report,
        &mut metadata,
        skip_batch,
        Path::new("src/math.proba"),
        34,
    ));
    assert_eq!(metadata.duration_ms(&key), 34);

    // Failed and blocked batches return true for fail-fast and preserve order.
    let fail_batch = ProbaReport {
        results: vec![case_result(
            "ignored.proba",
            "",
            "boom",
            CaseOutcome::Failed {
                message: "assertion failed".to_owned(),
            },
            &[],
            &[],
        )],
    };
    assert!(record_case_results(
        &mut report,
        &mut metadata,
        fail_batch,
        Path::new("src/fail.proba"),
        56,
    ));
    let block_batch = ProbaReport {
        results: vec![case_result(
            "ignored.proba",
            "",
            "unsupported",
            CaseOutcome::Blocked {
                reason: "unsupported MIR lowering: op (src/block.proba)".to_owned(),
            },
            &[],
            &[],
        )],
    };
    assert!(record_case_results(
        &mut report,
        &mut metadata,
        block_batch,
        Path::new("src/block.proba"),
        0,
    ));

    let keys: Vec<_> = report.results.iter().map(result_key).collect();
    assert_eq!(
        keys,
        [
            "src/math.proba::math/adds",
            "src/math.proba::math/adds",
            "src/fail.proba::boom",
            "src/block.proba::unsupported",
        ]
    );
}

#[test]
fn snapshots_cover_normal_skipped_blocked_failed_and_list_reports() {
    let passed = case_result(
        "src/ok.proba",
        "suite",
        "ok_case",
        CaseOutcome::Passed,
        &["ok stdout"],
        &["ok stderr"],
    );
    let skipped = case_result(
        "src/skip.proba",
        "",
        "skip_case",
        CaseOutcome::Skipped {
            reason: "wip".to_owned(),
        },
        &["skip stdout"],
        &["skip stderr"],
    );
    let blocked_z = case_result(
        "src/b.proba",
        "",
        "blocked_z",
        CaseOutcome::Blocked {
            reason: "clif target declines: tensor op; gaps: shape (src/b.proba)".to_owned(),
        },
        &[],
        &[],
    );
    let blocked_a1 = case_result(
        "src/c.proba",
        "g",
        "blocked_a1",
        CaseOutcome::Blocked {
            reason: "unsupported MIR lowering: missing op (src/c.proba)".to_owned(),
        },
        &[],
        &[],
    );
    let blocked_a2 = case_result(
        "src/a.proba",
        "g",
        "blocked_a2",
        CaseOutcome::Blocked {
            reason: "MIR lowering failed: unsupported MIR lowering: missing op (src/a.proba)"
                .to_owned(),
        },
        &[],
        &[],
    );
    let failed = case_result(
        "src/fail.proba",
        "suite",
        "fail_case",
        CaseOutcome::Failed {
            message: "expected 1 == 2".to_owned(),
        },
        &["fail stdout"],
        &["fail stderr"],
    );

    let report = ProbaReport {
        results: vec![passed, skipped, blocked_z, blocked_a1, blocked_a2, failed],
    };
    let mut metadata = RunMetadata::default();
    metadata.record_duration(&report.results[0], 11);
    metadata.record_duration(&report.results[1], 0);
    metadata.record_duration(&report.results[2], 22);
    metadata.record_duration(&report.results[3], 33);
    metadata.record_duration(&report.results[4], 44);
    metadata.record_duration(&report.results[5], 55);

    // nocapture = false: passed output suppressed, failed output replayed, block/skip omit replay.
    let (stdout, stderr, combined) = capture_text(&report, false, &metadata, false);
    assert_eq!(
        stdout,
        [
            "ok   src/ok.proba::suite/ok_case (11 ms)",
            "skip src/skip.proba::skip_case (wip; 0 ms)",
            "block src/b.proba::blocked_z (22 ms)",
            "block src/c.proba::g/blocked_a1 (33 ms)",
            "block src/a.proba::g/blocked_a2 (44 ms)",
            "FAIL src/fail.proba::suite/fail_case (55 ms)",
            "fail stdout",
            &format_summary(&report),
        ]
    );
    assert_eq!(
        stderr,
        [
            "  clif target declines: tensor op; gaps: shape (src/b.proba)",
            "  unsupported MIR lowering: missing op (src/c.proba)",
            "  MIR lowering failed: unsupported MIR lowering: missing op (src/a.proba)",
            "fail stderr",
            "  expected 1 == 2",
        ]
    );
    assert_eq!(combined.last(), Some(&("out", format_summary(&report))));

    // nocapture = true replays passed output right after the ok line.
    let (stdout_nc, stderr_nc, _) = capture_text(&report, true, &metadata, false);
    assert_eq!(stdout_nc[0], "ok   src/ok.proba::suite/ok_case (11 ms)");
    assert_eq!(stdout_nc[1], "ok stdout");
    assert_eq!(stderr_nc[0], "ok stderr");

    // Parsed JSON preserves field spelling, report ordering, and sorted census gaps.
    let json = roundtrip_json(&report, &metadata, false);
    assert_eq!(json["success"], false);
    assert_eq!(json["passed"], 1);
    assert_eq!(json["failed"], 1);
    assert_eq!(json["blocked"], 3);
    assert_eq!(json["skipped"], 1);
    assert_eq!(
        json["cases"][0],
        serde_json::json!({
            "path": "src/ok.proba::suite/ok_case",
            "unit": "src/ok.proba",
            "name": "ok_case",
            "suite": "suite",
            "status": "passed",
            "duration_ms": 11,
            "reason": null,
            "gap": null,
        })
    );
    assert_eq!(
        json["cases"][1],
        serde_json::json!({
            "path": "src/skip.proba::skip_case",
            "unit": "src/skip.proba",
            "name": "skip_case",
            "suite": "",
            "status": "skipped",
            "duration_ms": 0,
            "reason": "wip",
            "gap": null,
        })
    );
    assert_eq!(
        json["cases"][5],
        serde_json::json!({
            "path": "src/fail.proba::suite/fail_case",
            "unit": "src/fail.proba",
            "name": "fail_case",
            "suite": "suite",
            "status": "failed",
            "duration_ms": 55,
            "reason": "expected 1 == 2",
            "gap": null,
        })
    );
    assert_eq!(
        json["census"],
        serde_json::json!({
            "blocked": [
                {
                    "path": "src/b.proba::blocked_z",
                    "unit": "src/b.proba",
                    "name": "blocked_z",
                    "suite": "",
                    "gap": "tensor op",
                    "reason": "clif target declines: tensor op; gaps: shape (src/b.proba)",
                },
                {
                    "path": "src/c.proba::g/blocked_a1",
                    "unit": "src/c.proba",
                    "name": "blocked_a1",
                    "suite": "g",
                    "gap": "missing op",
                    "reason": "unsupported MIR lowering: missing op (src/c.proba)",
                },
                {
                    "path": "src/a.proba::g/blocked_a2",
                    "unit": "src/a.proba",
                    "name": "blocked_a2",
                    "suite": "g",
                    "gap": "missing op",
                    "reason": "MIR lowering failed: unsupported MIR lowering: missing op (src/a.proba)",
                },
            ],
            "gaps": [
                {
                    "gap": "missing op",
                    "count": 2,
                    "cases": [
                        "src/a.proba::g/blocked_a2",
                        "src/c.proba::g/blocked_a1",
                    ],
                },
                {
                    "gap": "tensor op",
                    "count": 1,
                    "cases": [
                        "src/b.proba::blocked_z",
                    ],
                },
            ],
        })
    );
    assert_eq!(json["census"], json_census_value(&report, false));

    // List-only mode outputs paths only, labels JSON rows `listed`, and clears gap/census.
    let (list_out, list_err, _) = capture_text(&report, true, &metadata, true);
    assert_eq!(
        list_out,
        [
            "src/ok.proba::suite/ok_case",
            "src/skip.proba::skip_case",
            "src/b.proba::blocked_z",
            "src/c.proba::g/blocked_a1",
            "src/a.proba::g/blocked_a2",
            "src/fail.proba::suite/fail_case",
        ]
    );
    assert!(list_err.is_empty());

    let list_json = roundtrip_json(&report, &metadata, true);
    for case in list_json["cases"].as_array().expect("cases array") {
        assert_eq!(case["status"], "listed");
        assert!(case["gap"].is_null());
    }
    assert_eq!(
        list_json["census"],
        serde_json::json!({ "blocked": [], "gaps": [] })
    );
    assert_eq!(list_json["census"], json_census_value(&report, true));
    assert!(result_is_failure(&report.results[2]));
    assert!(result_is_failure(&report.results[5]));
    assert!(!result_is_failure(&report.results[0]));
    assert!(!result_is_failure(&report.results[1]));
}
