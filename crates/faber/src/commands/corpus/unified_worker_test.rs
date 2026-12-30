use super::*;
use crate::commands::corpus::manifest::{
    BehaviorDiagnostic, BehaviorStatus, ExitExpectation, ResolvedOutcome, TargetContract,
};
use crate::commands::corpus::{FileOracle, fixture::Fixture};
use std::collections::BTreeMap;
use std::io::Cursor;
use std::time::Duration;

fn request(index: usize) -> CaseRequest {
    let target = TargetContract {
        target: "clif-jit".into(),
        outcome: ResolvedOutcome::Rejects,
        reason: Some("reason".into()),
        phase: Some("lower".into()),
        group_declared_noop: false,
        from_target_override: true,
        inherited_from_interpreter: false,
        needs_device_only: false,
        device_mode: Some(crate::cli::DeviceMode::Eligible),
        engine: Some("cpu".into()),
        threads: Some(vec![1, 2]),
        args: vec!["arg".into()],
        working_dir: "work".into(),
        stdin: Some(Fixture::text("input")),
        stdout: Some(Fixture::text("output")),
        stderr: None,
        stdout_contains: Some("expected".into()),
        stderr_contains: vec!["diagnostic".into()],
        files: vec![FileOracle {
            path: "out".into(),
            sha256: "digest".into(),
        }],
        exit: ExitExpectation::NonZero,
        check_only: true,
        implicit_library: true,
        run_tests: true,
        reject_tokens: vec!["E0001".into()],
        run_timeout: Duration::from_secs(5),
        setup_timeout: Duration::from_secs(6),
    };
    let case = ManifestCase {
        index,
        id: format!("case-{index}"),
        fingerprint: Some("fingerprint".into()),
        category: None,
        domain: None,
        input: "input.fab".into(),
        working_dir: ".".into(),
        has_tests: false,
        test_only: false,
        needs_device_only: false,
        bound_target: None,
        package_library_home: None,
        behavior: BehaviorDiagnostic {
            status: BehaviorStatus::Runnable,
            stdin: None,
            stdout: None,
            stderr: None,
            stdout_contains: None,
            stderr_contains: vec![],
            exit: ExitExpectation::Exact(0),
            files: vec![],
            args: vec![],
            diagnostics: vec![],
            check_only: false,
        },
        targets: BTreeMap::from([("clif-jit".into(), target)]),
    };
    CaseRequest::new(
        case,
        vec!["clif-jit".into()],
        &UnifiedConfig::new(1, "unused".into()),
    )
}

fn frame(index: usize, generation: u64) -> Vec<u8> {
    let original = request(index);
    let payload = serde_json::to_vec(&original).expect("request");
    let decoded: CaseRequest = serde_json::from_slice(&payload).expect("request decode");
    assert_eq!(decoded.case, original.case);
    assert_eq!(decoded.targets, original.targets);
    encode_frame(
        &ControlRequest::Run {
            protocol_version: PROTOCOL_VERSION,
            report_index: index,
            case_id: format!("case-{index}"),
            target: "unified".into(),
            attempt: 1,
            worker_generation: generation,
            timeout_ms: 1000,
            workspace_dir: Some("workspace".into()),
            payload,
        },
        DEFAULT_MAX_FRAME_BYTES,
    )
    .expect("frame")
}

#[test]
fn preflight_helper_is_forwarded_and_old_requests_default_off() {
    let original = request(0);
    let mut config = UnifiedConfig::new(1, "unused".into());
    config.static_preflight_helper = Some("/checker".into());
    let forwarded = CaseRequest::new(original.case, original.targets, &config);
    let mut wire = serde_json::to_value(&forwarded).expect("serialize request");
    let decoded: CaseRequest = serde_json::from_value(wire.clone()).expect("decode request");
    assert_eq!(decoded.static_preflight_helper, Some("/checker".into()));
    wire.as_object_mut()
        .expect("object")
        .remove("static_preflight_helper");
    let old: CaseRequest = serde_json::from_value(wire).expect("old request");
    assert!(old.static_preflight_helper.is_none());
    let mut target = super::super::unified::TargetReport::failed("go", "build", "failure".into());
    target.preflight_note = Some("unavailable: missing helper".into());
    let target: super::super::unified::TargetReport =
        serde_json::from_value(serde_json::to_value(target).expect("encode target"))
            .expect("decode target");
    assert_eq!(
        target.preflight_note.as_deref(),
        Some("unavailable: missing helper")
    );
}

fn report(request: CaseRequest, _: PathBuf) -> Result<(CaseReport, bool), String> {
    Ok((
        CaseReport {
            index: request.case.index,
            case_id: request.case.id,
            fingerprint: request.case.fingerprint,
            frontend_analyses: 7,
            library_interfaces_analyzed: 2,
            shared_mir_lowerings: 1,
            dispatched_reanalyses: 3,
            cache: None,
            targets: BTreeMap::new(),
            prep_ms: 1.5,
            total_ms: 2.5,
        },
        true,
    ))
}

#[test]
fn two_jobs_round_trip_and_shutdown() {
    let mut bytes = frame(0, 9);
    bytes.extend(frame(1, 9));
    bytes.extend(
        encode_frame(
            &ControlRequest::Shutdown {
                protocol_version: PROTOCOL_VERSION,
            },
            DEFAULT_MAX_FRAME_BYTES,
        )
        .expect("shutdown"),
    );
    let mut output = vec![];
    serve(&mut Cursor::new(bytes), &mut output, report).expect("serve");
    let mut output = Cursor::new(output);
    for index in 0..2 {
        let response: ControlResponse = read_frame(&mut output, DEFAULT_MAX_FRAME_BYTES)
            .expect("frame")
            .expect("response");
        let ControlResponse::Completed {
            report_index,
            case_id,
            stdout,
            released,
            ..
        } = response
        else {
            panic!("completed")
        };
        let decoded: CaseReport = serde_json::from_slice(&stdout).expect("report");
        assert_eq!(
            (report_index, decoded.index, case_id),
            (index, index, format!("case-{index}"))
        );
        assert_eq!((decoded.frontend_analyses, decoded.total_ms), (7, 2.5));
        assert!(released);
    }
    assert!(
        read_frame::<_, ControlResponse>(&mut output, DEFAULT_MAX_FRAME_BYTES)
            .expect("end")
            .is_none()
    );
}

#[test]
fn malformed_oversized_and_stale_requests_fail_closed() {
    for bytes in [
        vec![1, 2, 3],
        {
            let mut b = b"FWR1".to_vec();
            b.extend(u32::MAX.to_le_bytes());
            b
        },
        {
            let mut b = frame(0, 1);
            b.extend(frame(1, 2));
            b
        },
    ] {
        assert!(serve(&mut Cursor::new(bytes), &mut vec![], report).is_err());
    }
    let mut mismatch = request(0);
    mismatch.case.id = "other".into();
    let bad_identity = ControlRequest::Run {
        protocol_version: PROTOCOL_VERSION,
        report_index: 0,
        case_id: "case-0".into(),
        target: "unified".into(),
        attempt: 1,
        worker_generation: 1,
        timeout_ms: 1000,
        workspace_dir: Some("workspace".into()),
        payload: serde_json::to_vec(&mismatch).expect("payload"),
    };
    assert!(
        serve(
            &mut Cursor::new(encode_frame(&bad_identity, DEFAULT_MAX_FRAME_BYTES).expect("frame")),
            &mut vec![],
            report
        )
        .is_err()
    );
    let mut bad = frame(0, 1);
    bad[8] = b'!';
    assert!(serve(&mut Cursor::new(bad), &mut vec![], report).is_err());
}

#[test]
fn policy_and_report_round_trip_preserve_details() {
    use radix::module::diagnostics::DiagnosticGroups;
    use radix::module::driver::{DiagnosticLevel, DiagnosticRule, DiagnosticSelector};
    let mut policy = DiagnosticPolicy::default();
    policy.deny_warnings = true;
    policy.cap = Some(CapLevel::Warn);
    policy.rules.push(DiagnosticRule::new(
        DiagnosticSelector::Warnings,
        DiagnosticLevel::Deny,
    ));
    policy.rules.push(DiagnosticRule::new(
        DiagnosticSelector::Group(DiagnosticGroups::PERF.union(DiagnosticGroups::STYLE)),
        DiagnosticLevel::Warn,
    ));
    policy.rules.push(DiagnosticRule::new(
        DiagnosticSelector::Code("warnings".into()),
        DiagnosticLevel::Allow,
    ));
    let encoded = serde_json::to_vec(&PolicyWire::from(&policy)).expect("policy encode");
    let decoded: PolicyWire = serde_json::from_slice(&encoded).expect("policy decode");
    assert_eq!(decoded.into_policy().expect("policy"), policy);

    let mut original = report(request(0), PathBuf::new()).expect("report").0;
    original.cache = Some(super::super::unified_cache::CacheTelemetry {
        status: super::super::unified_cache::CacheStatus::Miss,
        miss_reason: Some(super::super::unified_cache::CacheMissReason::Cold),
        reanalyzed_modules: 3,
        skipped_modules: 5,
        changed_module_ids: vec!["leaf".into()],
        baseline_digest: Some("digest".into()),
        verdicts_reused: false,
    });
    let mut target =
        super::super::unified::TargetReport::failed("clif-jit", "lower", "reason".into());
    target.status = "refused";
    target.refusal_class = Some(super::super::RefusalClass::Never);
    target.diagnostics = Some("diagnostics".into());
    target.exit_code = Some(4);
    target.reanalyses = 8;
    target.elapsed_ms = 4.5;
    target.controls = Some(Default::default());
    original.targets.insert("clif-jit".into(), target);
    let bytes = serde_json::to_vec(&original).expect("report encode");
    let decoded: CaseReport = serde_json::from_slice(&bytes).expect("report decode");
    let cache = decoded.cache.as_ref().expect("cache");
    assert_eq!(
        (
            cache.reanalyzed_modules,
            cache.skipped_modules,
            cache.changed_module_ids.as_slice()
        ),
        (3, 5, ["leaf".to_owned()].as_slice())
    );
    let target = &decoded.targets["clif-jit"];
    assert_eq!(
        (target.status, target.phase, target.diagnostics.as_deref()),
        ("refused", "lower", Some("diagnostics"))
    );
    assert_eq!(
        (target.reanalyses, target.elapsed_ms, target.exit_code),
        (8, 4.5, Some(4))
    );
    assert!(target.controls.is_some());
}

#[test]
fn every_production_phase_decodes() {
    use serde::de::IntoDeserializer;
    for phase in [
        "discover",
        "analyze",
        "qualify",
        "emit",
        "mir",
        "lir",
        "jit",
        "setup",
        "build",
        "link",
        "load",
        "run",
        "reanalysis",
        "test",
        "lower",
    ] {
        let decoded = deserialize_label::<
            serde::de::value::StrDeserializer<'_, serde::de::value::Error>,
        >(phase.into_deserializer())
        .expect("phase");
        assert_eq!(decoded, phase);
    }
}

#[test]
fn unreleased_completion_preserves_report_and_stops() {
    let mut input = frame(0, 1);
    input.extend(frame(1, 1));
    let mut output = Vec::new();
    serve(
        &mut Cursor::new(input),
        &mut output,
        |request, workspace| report(request, workspace).map(|(report, _)| (report, false)),
    )
    .expect("serve");
    let mut output = Cursor::new(output);
    let response: ControlResponse = read_frame(&mut output, DEFAULT_MAX_FRAME_BYTES)
        .expect("frame")
        .expect("response");
    let ControlResponse::Completed {
        released, stdout, ..
    } = response
    else {
        panic!("completed")
    };
    assert!(!released);
    let decoded: CaseReport = serde_json::from_slice(&stdout).expect("report");
    assert_eq!(decoded.case_id, "case-0");
    assert!(
        read_frame::<_, ControlResponse>(&mut output, DEFAULT_MAX_FRAME_BYTES)
            .expect("end")
            .is_none()
    );
}
