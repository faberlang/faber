use super::*;
use crate::FileOracle;
use crate::fixture::Fixture;
use crate::manifest::{ExitExpectation, ResolvedOutcome, TargetContract};
use crate::mesh::protocol::{
    ArtifactContent, ArtifactFile, PreJudgedOutcome, TargetJobResponse, Tier,
};
use std::path::PathBuf;
use std::time::Duration;

fn base_contract(target: &str) -> TargetContract {
    TargetContract {
        target: target.to_owned(),
        outcome: ResolvedOutcome::Pass,
        reason: None,
        phase: None,
        group_declared_noop: false,
        from_target_override: false,
        inherited_from_interpreter: false,
        needs_device_only: false,
        device_mode: None,
        engine: None,
        threads: None,
        args: Vec::new(),
        working_dir: PathBuf::from("."),
        stdin: None,
        stdout: None,
        stderr: None,
        stdout_contains: None,
        stderr_contains: Vec::new(),
        files: Vec::new(),
        exit: ExitExpectation::Exact(0),
        check_only: false,
        implicit_library: false,
        run_tests: false,
        reject_tokens: Vec::new(),
        run_timeout: Duration::from_secs(5),
        setup_timeout: Duration::from_secs(5),
    }
}

fn job_resp(ok: bool, phase: &str, exit_code: Option<i32>) -> TargetJobResponse {
    TargetJobResponse {
        job_id: "j-1".to_owned(),
        ok,
        phase: phase.to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: String::new(),
        exit_code,
        stdout: Vec::new(),
        stderr: Vec::new(),
        files: Vec::new(),
        timing_ms: 7,
    }
}

#[test]
fn check_tier_passes_runtime_only_oracles_without_execution() {
    let mut contract = base_contract("wasm");
    contract.stdout = Some(Fixture::text("42\n"));
    contract.exit = ExitExpectation::Exact(3);
    contract.files.push(FileOracle {
        path: PathBuf::from("out.txt"),
        sha256: handroll::sha256_hex(b"hello"),
    });

    let emit_ok = job_resp(true, "emit", None);
    let v = judge_target_response(
        "corpus/a.fab",
        Some("abc"),
        &contract,
        Tier::Check,
        &emit_ok,
    );
    assert_eq!(v.status, CaseStatus::Pass);
    assert_eq!(v.phase, "emit");
    assert_eq!(v.tier, Tier::Check);

    let pre = PreJudgedOutcome {
        target: "clif-jit".to_owned(),
        ok: true,
        phase: "run".to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: String::new(),
        timing_ms: 4,
    };
    let v2 = judge_pre_judged("corpus/a.fab", Some("abc"), &contract, Tier::Check, &pre);
    assert_eq!(v2.status, CaseStatus::Pass);
    assert_eq!(v2.phase, "check");
}

#[test]
fn reject_tokens_precedence_designed_vs_capability_refusal_vs_missing() {
    let mut contract = base_contract("go");
    contract.reject_tokens = vec!["E0297".to_owned()];

    let mut matched = job_resp(false, "check", None);
    matched.diagnostics = "error[E0297]: invalid type".to_owned();
    let v = judge_target_response("c", None, &contract, Tier::Check, &matched);
    assert_eq!(v.status, CaseStatus::Refused);
    assert_eq!(v.refusal, Some(RefusalClass::Designed));
    assert_eq!(v.refusal_feature, None);

    let mut cap_instead = job_resp(false, "emit", None);
    cap_instead.diagnostics = "error: unsupported MIR feature `async` in fn main".to_owned();
    let v2 = judge_target_response("c", None, &contract, Tier::Check, &cap_instead);
    assert_eq!(v2.status, CaseStatus::Refused);
    assert_eq!(v2.refusal, Some(RefusalClass::NotYet));
    assert_eq!(v2.refusal_feature.as_deref(), Some("lir:async"));

    let mut succeeded = job_resp(true, "check", None);
    succeeded.diagnostics = String::new();
    let v3 = judge_target_response("c", None, &contract, Tier::Check, &succeeded);
    assert_eq!(v3.status, CaseStatus::Fail);

    contract.reject_tokens = vec!["E0297".to_owned(), "E0310".to_owned()];
    let mut partial = job_resp(false, "check", None);
    partial.diagnostics = "error[E0297]: only one".to_owned();
    let v4 = judge_target_response("c", None, &contract, Tier::Check, &partial);
    assert_eq!(v4.status, CaseStatus::Fail);
    assert!(v4.reason.unwrap().contains("E0310"));

    // Expected stderr fragment must also match a designed reject.
    contract.reject_tokens = vec!["E0297".to_owned()];
    contract.stderr_contains = vec!["expected-frag".to_owned()];
    let mut missing_frag = job_resp(false, "check", None);
    missing_frag.diagnostics = "error[E0297]: different text".to_owned();
    let v5 = judge_target_response("c", None, &contract, Tier::Check, &missing_frag);
    assert_eq!(v5.status, CaseStatus::Fail);
    assert!(v5.reason.unwrap().contains("expected-frag"));
}

#[test]
fn compile_reject_expectation_passes_on_matching_compile_failure() {
    let mut contract = base_contract("isa");
    contract.exit = ExitExpectation::NonZero;
    contract.stderr_contains = vec!["division by zero".to_owned()];

    let mut resp = job_resp(false, "emit", None);
    resp.diagnostics = "error: constant division by zero".to_owned();
    let v = judge_target_response("c", None, &contract, Tier::Check, &resp);
    assert_eq!(v.status, CaseStatus::Pass);
    assert_eq!(v.refusal, None);
    assert!(v.reason.unwrap().contains("compile-time rejection matched"));

    // Without matching fragment it remains a failure.
    let mut miss = job_resp(false, "emit", None);
    miss.diagnostics = "error: internal lowering bug".to_owned();
    let v2 = judge_target_response("c", None, &contract, Tier::Check, &miss);
    assert_eq!(v2.status, CaseStatus::Fail);

    // At check tier, a clean compile on a runtime-only trap oracle also passes.
    let ok = job_resp(true, "check", None);
    let v3 = judge_target_response("c", None, &contract, Tier::Check, &ok);
    assert_eq!(v3.status, CaseStatus::Pass);
}

#[test]
fn capability_refusals_classify_not_yet_and_never_and_ignore_spoofed_designed() {
    let contract = base_contract("evm");

    let mut plugin_not_yet = job_resp(false, "emit", None);
    plugin_not_yet.diagnostics =
        "error: [main.fab:1:1]: [not_yet] missing feature [floats] (f64)".to_owned();
    let v = judge_target_response("c", None, &contract, Tier::Check, &plugin_not_yet);
    assert_eq!(v.status, CaseStatus::Refused);
    assert_eq!(v.refusal, Some(RefusalClass::NotYet));
    assert_eq!(v.refusal_feature.as_deref(), Some("floats"));

    let mut never = job_resp(false, "emit", None);
    never.diagnostics =
        "error: [main.fab:1:1]: [never] unsupported target feature [threads]".to_owned();
    let v2 = judge_target_response("c", None, &contract, Tier::Check, &never);
    assert_eq!(v2.status, CaseStatus::Refused);
    assert_eq!(v2.refusal, Some(RefusalClass::Never));
    assert_eq!(v2.refusal_feature.as_deref(), Some("threads"));

    // Worker self-reporting "designed" without reject_tokens must NOT become Refused::Designed.
    let mut spoof = job_resp(false, "check", None);
    spoof.refusal_class = Some("designed".to_owned());
    spoof.diagnostics = "error: unexpected crash".to_owned();
    let v3 = judge_target_response("c", None, &contract, Tier::Check, &spoof);
    assert_eq!(v3.status, CaseStatus::Fail);

    // An `error[E1765]` wrapper line must not override a structured `never` JSON refusal.
    let mut wrapped_never = job_resp(false, "emit", None);
    wrapped_never.diagnostics = "error[E1765] codegen\n{\"kind\":\"refusal\",\"category\":\"never\",\"issue\":\"threads_never\",\"target\":\"evm\",\"shape\":\"thread\",\"message\":\"never\"}\n".to_owned();
    let v4 = judge_target_response("c", None, &contract, Tier::Check, &wrapped_never);
    assert_eq!(v4.status, CaseStatus::Refused);
    assert_eq!(v4.refusal, Some(RefusalClass::Never));
    assert_eq!(v4.refusal_feature.as_deref(), Some("threads_never"));

    // Explicit `E1765` reject token still matches through the wrapper prefix.
    let mut reject_contract = base_contract("evm");
    reject_contract.reject_tokens = vec!["E1765".to_owned()];
    let v5 = judge_target_response("c", None, &reject_contract, Tier::Check, &wrapped_never);
    assert_eq!(v5.status, CaseStatus::Refused);
    assert_eq!(v5.refusal, Some(RefusalClass::Designed));
}

#[test]
fn run_tier_judges_exit_stdout_stderr_sanitizer_and_file_oracles() {
    let mut contract = base_contract("c");
    contract.stdout = Some(Fixture::text("hello world\n"));
    contract.stderr = Some(Fixture::text("warn line\n"));
    contract.stdout_contains = Some("hello".to_owned());
    contract.stderr_contains = vec!["warn".to_owned()];
    contract.files.push(FileOracle {
        path: PathBuf::from("artifact.bin"),
        sha256: handroll::sha256_hex(b"\x01\x02\x03"),
    });

    let mut ok = job_resp(true, "run", Some(0));
    ok.stdout = b"hello world\n".to_vec();
    ok.stderr = b"engine: host\nwarn line\n".to_vec();
    ok.files = vec![ArtifactFile {
        path: "artifact.bin".to_owned(),
        content: ArtifactContent::Bytes(vec![1, 2, 3]),
    }];
    assert_eq!(
        judge_target_response("c", None, &contract, Tier::Run, &ok).status,
        CaseStatus::Pass
    );

    let mut bad_file = ok.clone();
    bad_file.files[0].content = ArtifactContent::Bytes(vec![9, 9, 9]);
    let vf = judge_target_response("c", None, &contract, Tier::Run, &bad_file);
    assert_eq!(vf.status, CaseStatus::Fail);
    assert!(vf.reason.unwrap().contains("artifact.bin"));

    let mut missing_file = ok.clone();
    missing_file.files.clear();
    let vm = judge_target_response("c", None, &contract, Tier::Run, &missing_file);
    assert_eq!(vm.status, CaseStatus::Fail);
    assert!(vm.reason.unwrap().contains("<missing>"));

    let mut bad_stdout = ok.clone();
    bad_stdout.stdout = b"wrong\n".to_vec();
    assert_eq!(
        judge_target_response("c", None, &contract, Tier::Run, &bad_stdout).status,
        CaseStatus::Fail
    );

    let mut bad_exit = ok.clone();
    bad_exit.exit_code = Some(2);
    assert_eq!(
        judge_target_response("c", None, &contract, Tier::Run, &bad_exit).status,
        CaseStatus::Fail
    );

    let mut san = ok;
    san.stderr = b"AddressSanitizer: heap-use-after-free\n".to_vec();
    let vs = judge_target_response("c", None, &contract, Tier::Run, &san);
    assert_eq!(vs.status, CaseStatus::Fail);
    assert_eq!(vs.reason.as_deref(), Some("sanitizer report on stderr"));

    // Nonzero exit suppresses exact stderr golden comparison (trap wording differs by target).
    let mut trap = base_contract("c");
    trap.exit = ExitExpectation::NonZero;
    trap.stderr = Some(Fixture::text("reference trap message\n"));
    trap.stderr_contains = vec!["overflow".to_owned()];
    let mut trap_resp = job_resp(false, "run", Some(1));
    trap_resp.stderr = b"c target overflow fault\n".to_vec();
    assert_eq!(
        judge_target_response("c", None, &trap, Tier::Run, &trap_resp).status,
        CaseStatus::Pass
    );
}

#[test]
fn not_applicable_and_jsonl_case_and_summary_rows_match_schema() {
    let mut na_contract = base_contract("wasm");
    na_contract.outcome = ResolvedOutcome::NotApplicable;
    na_contract.reason = Some("needs-device".to_owned());

    let na_v = judge_target_response(
        "corpus/dev.fab",
        Some("fp0"),
        &na_contract,
        Tier::Check,
        &job_resp(true, "check", None),
    );
    assert_eq!(na_v.status, CaseStatus::NotApplicable);
    assert_eq!(na_v.reason.as_deref(), Some("needs-device"));

    let pass_v = CaseVerdict {
        case_id: "corpus/ok.fab".to_owned(),
        target: "wasm".to_owned(),
        tier: Tier::Check,
        status: CaseStatus::Pass,
        phase: "emit".to_owned(),
        fingerprint: Some("fp1".to_owned()),
        reason: None,
        refusal: None,
        refusal_feature: None,
        timing_ms: 5,
    };
    let case_json: Value = serde_json::from_str(&pass_v.to_jsonl_line().unwrap()).unwrap();
    for key in [
        "schema",
        "type",
        "mode",
        "tier",
        "case",
        "target",
        "status",
        "phase",
        "fingerprint",
        "reason",
        "refusal",
        "refusal_feature",
        "timing_ms",
    ] {
        assert!(case_json.get(key).is_some(), "missing key {key}");
    }
    assert_eq!(case_json["schema"], 1);
    assert_eq!(case_json["type"], "case");
    assert_eq!(case_json["mode"], "mesh");
    assert_eq!(case_json["tier"], "check");

    let mut summary = TargetSummary::new("wasm", Tier::Check);
    assert_eq!(summary.status(), "no-applicable-cases");
    summary.record(&na_v);
    assert_eq!(summary.status(), "no-applicable-cases");
    summary.record(&pass_v);
    assert_eq!(summary.status(), "pass");
    summary.record(&CaseVerdict {
        case_id: "corpus/r1.fab".to_owned(),
        target: "wasm".to_owned(),
        tier: Tier::Check,
        status: CaseStatus::Refused,
        phase: "emit".to_owned(),
        fingerprint: None,
        reason: Some("not-yet".to_owned()),
        refusal: Some(RefusalClass::NotYet),
        refusal_feature: Some("lir:async".to_owned()),
        timing_ms: 3,
    });
    let sum_json: Value = serde_json::from_str(&summary.to_jsonl_line().unwrap()).unwrap();
    assert_eq!(sum_json["schema"], 1);
    assert_eq!(sum_json["type"], "summary");
    assert_eq!(sum_json["mode"], "mesh");
    assert_eq!(sum_json["tier"], "check");
    assert_eq!(sum_json["target"], "wasm");
    assert_eq!(sum_json["cases"], 3);
    assert_eq!(sum_json["passed"], 1);
    assert_eq!(sum_json["refused"], 1);
    assert_eq!(sum_json["refused_not_yet"], 1);
    assert_eq!(sum_json["refusal_features"]["lir:async"], 1);
    assert_eq!(sum_json["not_applicable"], 1);
    assert_eq!(sum_json["failed"], 0);
    assert_eq!(sum_json["status"], "pass");
}

#[test]
fn judge_pre_judged_respects_not_applicable_phase() {
    let mut contract = base_contract("wgsl");
    contract.outcome = ResolvedOutcome::Rejects;
    contract.reject_tokens = vec!["E9999".to_owned()];
    let outcome = PreJudgedOutcome {
        target: "wgsl".to_owned(),
        ok: true,
        phase: "not-applicable".to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: "single-file-only target on multi-file package".to_owned(),
        timing_ms: 0,
    };
    let verdict = judge_pre_judged("case-na", None, &contract, Tier::Check, &outcome);
    assert_eq!(verdict.status, CaseStatus::NotApplicable);
    assert_eq!(verdict.phase, "not-applicable");
    assert_eq!(
        verdict.reason.as_deref(),
        Some("single-file-only target on multi-file package")
    );
}
