use super::*;
use radix::module::diagnostics::Severity;

fn arg<'a>(diagnostic: &'a Diagnostic, name: &str) -> Option<&'a str> {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

#[test]
fn one_line_keeps_the_first_line_and_drops_the_generic_envelopes() {
    assert_eq!(
        one_line(
            "code generation failed: clif target declines: optional parameter omission\nsecond line"
        ),
        "optional parameter omission"
    );
    assert_eq!(one_line("  spaced \t out   words \n"), "spaced out words");
    assert_eq!(one_line(""), "");
}

#[test]
fn one_line_cuts_a_long_decline_with_an_ellipsis() {
    let long = "x".repeat(MAX_DETAIL_CHARS + 50);
    let cut = one_line(&long);
    assert_eq!(cut.chars().count(), MAX_DETAIL_CHARS + 3);
    assert!(cut.ends_with("..."));
}

#[test]
fn every_host_fallback_has_a_distinct_one_line_detail() {
    let reasons = [
        HostFallback::NoJitInBuild,
        HostFallback::Stats,
        HostFallback::ShuffleSeed,
        HostFallback::Archive,
        HostFallback::CliEntry,
        HostFallback::FileImports,
        HostFallback::Cluster,
        HostFallback::NoDeviceRuntime,
        HostFallback::JitDeclined("runtime call X\nmore".to_owned()),
        HostFallback::KernelHostDeclined("provider call Y".to_owned()),
    ];
    let details: Vec<String> = reasons.iter().map(HostFallback::detail).collect();
    for detail in &details {
        assert!(!detail.is_empty() && !detail.contains('\n'), "{detail:?}");
    }
    let distinct: std::collections::BTreeSet<_> = details.iter().collect();
    assert_eq!(distinct.len(), details.len());
    assert!(details[8].ends_with("runtime call X"));
}

#[test]
fn the_host_note_is_an_info_diagnostic_carrying_its_detail() {
    let note = host_interpreter_diagnostic(&HostFallback::Stats, false);
    assert_eq!(note.severity, Severity::Info);
    assert_eq!(note.code, Some(HOST_INTERPRETER_CODE));
    assert_eq!(
        arg(&note, "detail"),
        Some(HostFallback::Stats.detail().as_str())
    );
    assert_eq!(note.issue(), None);
    assert_eq!(arg(&note, exit_status::CLASS_ARG), None);
}

#[test]
fn host_jit_declines_are_refused_by_default_with_reference_guidance() {
    for reason in [
        HostFallback::JitDeclined("optional parameter omission".to_owned()),
        HostFallback::KernelHostDeclined("unsupported host call".to_owned()),
    ] {
        let refusal = host_interpreter_diagnostic(&reason, false);
        assert_eq!(refusal.severity, Severity::Error);
        assert_eq!(refusal.code, Some(HOST_INTERPRETER_CODE));
        assert_eq!(refusal.issue(), Some("refused"));
        assert_eq!(arg(&refusal, "detail"), Some(reason.detail().as_str()));
        assert_eq!(arg(&refusal, "mode"), Some(""));
        assert_eq!(
            arg(&refusal, "guidance"),
            Some("; use `--device reference` to run on the interpreter")
        );
        assert_eq!(
            exit_status::status_for_run_diagnostic(&refusal),
            exit_status::UNAVAILABLE
        );
    }
}

#[test]
fn the_strict_form_is_an_unavailable_error_with_the_refused_issue() {
    let refusal = host_interpreter_diagnostic(&HostFallback::CliEntry, true);
    assert_eq!(refusal.severity, Severity::Error);
    assert_eq!(refusal.code, Some(HOST_INTERPRETER_CODE));
    assert_eq!(refusal.issue(), Some("refused"));
    assert_eq!(
        arg(&refusal, "detail"),
        Some(HostFallback::CliEntry.detail().as_str())
    );
    assert_eq!(arg(&refusal, "mode"), Some(" (strict engine mode)"));
    assert_eq!(arg(&refusal, "guidance"), Some(""));
    assert_eq!(
        exit_status::status_for_run_diagnostic(&refusal),
        exit_status::UNAVAILABLE
    );

    let lane = lane_interpreter_diagnostic("step", "kernel body runtime call", true);
    assert_eq!(lane.severity, Severity::Error);
    assert_eq!(lane.code, Some(LANE_INTERPRETER_CODE));
    assert_eq!(lane.issue(), Some("refused"));
    assert_eq!(arg(&lane, "kernel"), Some("step"));
    assert_eq!(
        exit_status::status_for_run_diagnostic(&lane),
        exit_status::UNAVAILABLE
    );
}

#[test]
fn the_lane_note_names_the_kernel_and_the_decline() {
    let note = lane_interpreter_diagnostic("step", "kernel unsigned constant", false);
    assert_eq!(note.severity, Severity::Info);
    assert_eq!(note.code, Some(LANE_INTERPRETER_CODE));
    assert_eq!(arg(&note, "kernel"), Some("step"));
    assert_eq!(arg(&note, "detail"), Some("kernel unsigned constant"));
    assert_eq!(note.issue(), None);
}

#[test]
fn a_kernel_is_reported_once_per_cause_however_often_its_image_is_built() {
    // Names no other test uses, because the report set is process-wide.
    let key = |kernel: &str, detail: &str| format!("{kernel}\u{0}{detail}");
    for _ in 0..3 {
        note_lane_interpreter("engine_route_test_once", "kernel body runtime call")
            .expect("a note, not a refusal, when strict mode is off");
    }
    note_lane_interpreter("engine_route_test_once", "another cause").expect("note");
    let seen = REPORTED_KERNELS.lock().expect("report set");
    assert!(seen.contains(&key("engine_route_test_once", "kernel body runtime call")));
    assert!(seen.contains(&key("engine_route_test_once", "another cause")));
    assert_eq!(
        seen.iter()
            .filter(|entry| entry.starts_with("engine_route_test_once\u{0}"))
            .count(),
        2
    );
}
