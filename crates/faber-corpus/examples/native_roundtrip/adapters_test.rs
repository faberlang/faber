use super::common::{
    candidate_status_from_outcome, read_json_file, reference_stage_from_candidate,
    response_to_candidate_record,
};
use super::coverage::{CoverageArgs, run_coverage_cmd};
use super::judge::{
    JUDGE_DIFFS_DIR, JUDGE_ROWS_FILE, JUDGE_SUMMARY_FILE, JudgeArgs, JudgeReport, JudgeStatus,
    run_judge,
};
use super::requests::{RequestsArgs, run_requests};
use super::self_check::{
    HIR_PROBE_REPORT_FILE, SELF_CHECK_REPORT_FILE, SelfCheckArgs, run_self_check,
};
use faber_corpus::native_roundtrip::compare::{
    CandidateStatus, CompareFailureKind, DEFAULT_MAX_DIFF_BYTES, DEFAULT_MAX_DIFF_LINES,
    RowVerdict, RunVerdict,
};
use faber_corpus::native_roundtrip::controls::{
    ControlKind, ExpectedFailureCategory, ProbeVerdict,
};
use faber_corpus::native_roundtrip::coverage::{
    A6_CASE_COUNT, COVERAGE_INDEX_FILE, COVERAGE_ROWS_FILE, COVERAGE_SMOKE_FILE,
    COVERAGE_SUMMARY_FILE, CoverageStatus, CoverageSummary, SourceInventoryEntry,
};
use faber_corpus::native_roundtrip::protocol::{
    BatchCaseRequest, BatchResponseEnd, BatchResponseSet, CONTEXT_SUBDIR, CandidateCaseResponse,
    CandidateOutcome, CandidateStage, INPUTS_SUBDIR, OUTPUT_SUBDIR, PROTOCOL_SCHEMA_VERSION,
    ProviderInfo, REQUESTS_FILE, RESPONSES_FILE, ResponseProvenance, SectionRoles,
    read_batch_requests, read_batch_responses,
};
use faber_corpus::native_roundtrip::reference::ReferenceStage;
use faber_corpus::native_roundtrip::snapshot::{
    BaselineEligibility, BaselineOptions, MANIFEST_FILE, RESULTS_FILE, SNAPSHOT_FILE,
    SnapshotMetadata, capture_baseline,
};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

struct SyntheticFixture {
    _tmp: TempDir,
    repo_root: PathBuf,
    suite_dir: PathBuf,
    library_home: PathBuf,
    baseline_dir: PathBuf,
}

fn real_repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

#[cfg(unix)]
fn link_dir_or_file(src: &Path, dst: &Path) -> Result<(), String> {
    std::os::unix::fs::symlink(src, dst).map_err(|error| {
        format!(
            "cannot symlink {} -> {}: {error}",
            src.display(),
            dst.display()
        )
    })
}

fn build_synthetic_fixture() -> Result<SyntheticFixture, String> {
    let real_root = real_repo_root();
    let tmp = TempDir::new().map_err(|error| format!("cannot create tempdir: {error}"))?;
    let repo_root = tmp.path().join("repo");
    let suite_dir = repo_root.join("corpus/reference");
    let cases_dir = suite_dir.join("cases");
    fs::create_dir_all(cases_dir.join("ok"))
        .map_err(|error| format!("cannot create ok case dir: {error}"))?;
    fs::create_dir_all(cases_dir.join("bad"))
        .map_err(|error| format!("cannot create bad case dir: {error}"))?;

    // Copy bootstrap.toml and locale/ so git repo is self-contained and clean without symlinks
    // inside locale/ tree traversal.
    fs::copy(
        real_root.join("bootstrap.toml"),
        repo_root.join("bootstrap.toml"),
    )
    .map_err(|error| format!("cannot copy bootstrap.toml: {error}"))?;
    copy_dir_recursive(&real_root.join("locale"), &repo_root.join("locale"))?;

    let library_home = repo_root.join("native");
    link_dir_or_file(&real_root.join("native"), &library_home)?;

    fs::write(
        suite_dir.join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\ngroup = \"language\"\n",
    )
    .map_err(|error| format!("cannot write corpus.toml: {error}"))?;

    fs::write(
        cases_dir.join("ok/answer.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"faber:console\"\n\n@ public\nfn answer() → signed {\n    return 42\n}\n\nmain {\n    console.out ⇇ \"§\\n\"(answer())\n}\n",
    )
    .map_err(|error| format!("cannot write ok/answer.fab: {error}"))?;

    fs::copy(
        real_root.join("corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab"),
        cases_dir.join("bad/mismatch.fab"),
    )
    .map_err(|error| format!("cannot copy reject fixture: {error}"))?;

    let probe_rel = faber_corpus::native_roundtrip::controls::HIR_MUTATION_PROBE_FIXTURE_REL;
    let probe_dst = repo_root.join(probe_rel);
    if let Some(parent) = probe_dst.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create probe fixture dir: {error}"))?;
    }
    fs::copy(real_root.join(probe_rel), &probe_dst)
        .map_err(|error| format!("cannot copy probe fixture: {error}"))?;

    // Initialize a clean git repository so capture_baseline marks git_dirty = false.
    run_git(&repo_root, &["init", "-q"])?;
    run_git(
        &repo_root,
        &["config", "user.email", "test@example.invalid"],
    )?;
    run_git(&repo_root, &["config", "user.name", "Test"])?;
    fs::write(repo_root.join(".gitignore"), "native\n")
        .map_err(|error| format!("cannot write .gitignore: {error}"))?;
    run_git(&repo_root, &["add", "."])?;
    run_git(&repo_root, &["commit", "-q", "-m", "fixture"])?;

    let baseline_dir = tmp.path().join("baseline");
    let report = capture_baseline(&BaselineOptions {
        suite: suite_dir.clone(),
        out_dir: baseline_dir.clone(),
        case_filter: None,
        library_home: Some(real_root.join("native")),
        jobs: 1,
    })?;
    assert_eq!(
        report.metadata.eligibility,
        BaselineEligibility::EligibleGreen,
        "synthetic baseline should be eligible_green, blockers={:?}",
        report.metadata.eligibility_blockers
    );
    assert_eq!(report.case_count, 2);

    Ok(SyntheticFixture {
        _tmp: tmp,
        repo_root,
        suite_dir,
        library_home: real_root.join("native"),
        baseline_dir,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|error| format!("cannot create {}: {error}", dst.display()))?;
    for entry in
        fs::read_dir(src).map_err(|error| format!("cannot read {}: {error}", src.display()))?
    {
        let entry = entry.map_err(|error| format!("cannot iterate {}: {error}", src.display()))?;
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_recursive(&path, &target)?;
        } else {
            fs::copy(&path, &target).map_err(|error| {
                format!(
                    "cannot copy {} -> {}: {error}",
                    path.display(),
                    target.display()
                )
            })?;
        }
    }
    Ok(())
}

fn run_git(repo_root: &Path, args: &[&str]) -> Result<(), String> {
    let status = Command::new("git")
        .current_dir(repo_root)
        .args(args)
        .status()
        .map_err(|error| format!("failed to run git {args:?}: {error}"))?;
    if !status.success() {
        return Err(format!("git {args:?} failed with {status}"));
    }
    Ok(())
}

#[test]
fn b1_to_b2_adapter_maps_outcomes_and_stages_distinctly() -> Result<(), String> {
    assert_eq!(
        candidate_status_from_outcome(CandidateOutcome::Emitted, CandidateStage::Complete),
        CandidateStatus::Emitted
    );
    assert_eq!(
        candidate_status_from_outcome(
            CandidateOutcome::SourceError,
            CandidateStage::SourceAnalysis
        ),
        CandidateStatus::Rejected
    );
    assert_eq!(
        candidate_status_from_outcome(CandidateOutcome::Unsupported, CandidateStage::Prepare),
        CandidateStatus::Unsupported
    );
    assert_eq!(
        candidate_status_from_outcome(CandidateOutcome::Failed, CandidateStage::Emit),
        CandidateStatus::PostSourceFailed
    );
    assert_eq!(
        candidate_status_from_outcome(CandidateOutcome::Failed, CandidateStage::Revalidate),
        CandidateStatus::PostSourceFailed
    );
    assert_eq!(
        candidate_status_from_outcome(CandidateOutcome::Failed, CandidateStage::Io),
        CandidateStatus::InfrastructureError
    );
    assert_eq!(
        reference_stage_from_candidate(CandidateStage::CommentPreserve),
        ReferenceStage::CommentPreserve
    );

    let sha = "a".repeat(64);
    let ctx = "b".repeat(64);
    let man = "c".repeat(64);
    let req = BatchCaseRequest {
        schema: PROTOCOL_SCHEMA_VERSION,
        case_id: "ok/a.fab".to_owned(),
        logical_path: "corpus/reference/cases/ok/a.fab".to_owned(),
        original_sha256: sha.clone(),
        locale: "en".to_owned(),
        relative_input_path: "ok/a.fab".to_owned(),
        library_context_sha256: ctx.clone(),
        section_roles: SectionRoles {
            has_program: true,
            has_test_section: false,
            test_only: false,
        },
    };
    let provider = ProviderInfo {
        name: "probe".to_owned(),
        version: "0.0.1".to_owned(),
        revision: "deadbeef".to_owned(),
        binary_sha256: None,
    };
    let resp = CandidateCaseResponse {
        schema: PROTOCOL_SCHEMA_VERSION,
        case_id: req.case_id.clone(),
        logical_path: req.logical_path.clone(),
        original_sha256: sha,
        locale: "en".to_owned(),
        provider: provider.clone(),
        provenance: ResponseProvenance {
            library_context_sha256: ctx.clone(),
            effective_locale: "en".to_owned(),
            generator_substituted: false,
            lane: None,
        },
        outcome: CandidateOutcome::Unsupported,
        stage: CandidateStage::Prepare,
        program_flags: None,
        test_flags: None,
        raw_program: None,
        raw_test: None,
        source_diagnostics: Vec::new(),
        post_source_diagnostics: Vec::new(),
        reason: Some("not implemented".to_owned()),
    };
    let set = BatchResponseSet {
        end: BatchResponseEnd {
            schema: PROTOCOL_SCHEMA_VERSION,
            response_count: 1,
            manifest_sha256: man.clone(),
            library_context_sha256: ctx,
            provider,
        },
        responses: vec![resp],
    };
    let cand = response_to_candidate_record(&req, &set.responses[0], &set, &[]);
    assert_eq!(cand.status, CandidateStatus::Unsupported);
    assert_eq!(cand.baseline_manifest_sha256, Some(man.as_str()));
    assert_eq!(cand.baseline_results_sha256, None);
    assert_eq!(cand.sections, None);
    assert_eq!(cand.detail, Some("not implemented"));
    assert!(!cand.used_recovery);
    Ok(())
}

#[test]
fn requests_judge_self_check_and_coverage_end_to_end() -> Result<(), String> {
    let fixture = build_synthetic_fixture()?;
    let tmp_root = fixture._tmp.path();

    // 1. requests refuses overlapping --control-out.
    let ws_overlap = tmp_root.join("ws-overlap");
    let overlap_err = run_requests(&RequestsArgs {
        baseline: fixture.baseline_dir.clone(),
        out: ws_overlap.clone(),
        suite_root: Some(fixture.suite_dir.clone()),
        library_home: Some(fixture.library_home.clone()),
        control_out: Some(ws_overlap.join("control")),
        provider_name: None,
        provider_version: None,
        provider_revision: None,
    });
    assert!(overlap_err.is_err(), "overlapping control_out must fail");

    // 2. requests exports a clean oracle-free workspace and separate Rust control responses.
    let ws_dir = tmp_root.join("workspace");
    let ctrl_dir = tmp_root.join("control");
    let req_report = run_requests(&RequestsArgs {
        baseline: fixture.baseline_dir.clone(),
        out: ws_dir.clone(),
        suite_root: Some(fixture.suite_dir.clone()),
        library_home: Some(fixture.library_home.clone()),
        control_out: Some(ctrl_dir.clone()),
        provider_name: None,
        provider_version: None,
        provider_revision: None,
    })?;
    assert_eq!(req_report.case_count, 2);
    assert!(ws_dir.join(INPUTS_SUBDIR).is_dir());
    assert!(ws_dir.join(CONTEXT_SUBDIR).is_dir());
    assert!(ws_dir.join(OUTPUT_SUBDIR).is_dir());
    assert!(ws_dir.join(REQUESTS_FILE).is_file());
    assert!(!ws_dir.join("corpus.toml").exists());
    assert!(!ws_dir.join(RESULTS_FILE).exists());
    assert!(!ws_dir.join(SNAPSHOT_FILE).exists());
    assert!(!ws_dir.join("blobs").exists());
    assert!(ctrl_dir.join(RESPONSES_FILE).is_file());

    let parsed_req = read_batch_requests(BufReader::new(
        File::open(ws_dir.join(REQUESTS_FILE))
            .map_err(|error| format!("cannot open requests.jsonl: {error}"))?,
    ))?;
    let parsed_resp = read_batch_responses(
        &parsed_req,
        BufReader::new(
            File::open(ctrl_dir.join(RESPONSES_FILE))
                .map_err(|error| format!("cannot open responses.jsonl: {error}"))?,
        ),
    )?;
    assert_eq!(parsed_resp.responses.len(), 2);

    // 3. judge passes cleanly on the independent Rust control responses.
    let judge_ok_dir = tmp_root.join("judge-ok");
    let judge_ok = run_judge(&JudgeArgs {
        baseline: fixture.baseline_dir.clone(),
        responses: ctrl_dir.clone(),
        out: judge_ok_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    })?;
    assert_eq!(judge_ok.status, JudgeStatus::Pass);
    assert_eq!(judge_ok.retained_failure_count, 0);
    assert!(judge_ok_dir.join(JUDGE_SUMMARY_FILE).is_file());
    assert!(judge_ok_dir.join(JUDGE_ROWS_FILE).is_file());

    // 4. judge preserves distinct failure statuses.
    // 4a. Value mutation -> JudgeStatus::Fail with retained failure diffs.
    let mut mutated_resp = parsed_resp.clone();
    if let Some(emitted) = mutated_resp
        .responses
        .iter_mut()
        .find(|row| row.outcome == CandidateOutcome::Emitted)
        && let Some(raw) = emitted.raw_program.as_mut()
    {
        let new_body = raw.body.replace("42", "43");
        raw.sha256 = handroll::sha256_hex(new_body.as_bytes());
        raw.bytes = new_body.len();
        raw.body = new_body;
    }
    let mutated_path = tmp_root.join("mutated-responses.jsonl");
    write_responses_to_file(&parsed_req, &mutated_resp, &mutated_path)?;
    let judge_fail_dir = tmp_root.join("judge-fail");
    let fail_res = run_judge(&JudgeArgs {
        baseline: fixture.baseline_dir.clone(),
        responses: mutated_path,
        out: judge_fail_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    });
    assert!(fail_res.is_err(), "mutated response must fail judge");
    let fail_report: JudgeReport = read_json_file(&judge_fail_dir.join(JUDGE_SUMMARY_FILE))?;
    assert_eq!(fail_report.status, JudgeStatus::Fail);
    assert_eq!(fail_report.retained_failure_count, 1);
    assert!(judge_fail_dir.join(JUDGE_DIFFS_DIR).is_dir());

    // 4b. Unsupported response -> distinct CompareFailureKind::UnsupportedResult.
    let mut unsup_resp = parsed_resp.clone();
    if let Some(emitted) = unsup_resp
        .responses
        .iter_mut()
        .find(|row| row.outcome == CandidateOutcome::Emitted)
    {
        emitted.outcome = CandidateOutcome::Unsupported;
        emitted.stage = CandidateStage::Prepare;
        emitted.raw_program = None;
        emitted.program_flags = None;
        emitted.reason = Some("unsupported feature".to_owned());
    }
    let unsup_path = tmp_root.join("unsup-responses.jsonl");
    write_responses_to_file(&parsed_req, &unsup_resp, &unsup_path)?;
    let judge_unsup_dir = tmp_root.join("judge-unsup");
    let unsup_res = run_judge(&JudgeArgs {
        baseline: fixture.baseline_dir.clone(),
        responses: unsup_path,
        out: judge_unsup_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    });
    assert!(unsup_res.is_err(), "unsupported response must fail judge");
    let unsup_report: JudgeReport = read_json_file(&judge_unsup_dir.join(JUDGE_SUMMARY_FILE))?;
    assert_eq!(unsup_report.status, JudgeStatus::Fail);
    let cmp_unsup = unsup_report
        .compare
        .ok_or_else(|| "missing compare summary for unsupported".to_owned())?;
    assert!(
        cmp_unsup
            .rows
            .iter()
            .any(|row| row.failure_kind == Some(CompareFailureKind::UnsupportedResult))
    );

    // 4c. Incomplete (missing trailing newline) -> IncompleteTransport.
    let raw_ctrl = fs::read_to_string(ctrl_dir.join(RESPONSES_FILE))
        .map_err(|error| format!("cannot read control responses: {error}"))?;
    let truncated_path = tmp_root.join("truncated-responses.jsonl");
    fs::write(&truncated_path, raw_ctrl.trim_end_matches('\n'))
        .map_err(|error| format!("cannot write truncated responses: {error}"))?;
    let judge_trunc_dir = tmp_root.join("judge-trunc");
    let trunc_res = run_judge(&JudgeArgs {
        baseline: fixture.baseline_dir.clone(),
        responses: truncated_path,
        out: judge_trunc_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    });
    assert!(trunc_res.is_err(), "truncated response must fail judge");
    let trunc_report: JudgeReport = read_json_file(&judge_trunc_dir.join(JUDGE_SUMMARY_FILE))?;
    assert_eq!(trunc_report.status, JudgeStatus::IncompleteTransport);

    // 4d. Corrupt JSON -> CorruptTransport.
    let corrupt_path = tmp_root.join("corrupt-responses.jsonl");
    fs::write(&corrupt_path, "{not valid json\n")
        .map_err(|error| format!("cannot write corrupt responses: {error}"))?;
    let judge_corrupt_dir = tmp_root.join("judge-corrupt");
    let corrupt_res = run_judge(&JudgeArgs {
        baseline: fixture.baseline_dir.clone(),
        responses: corrupt_path,
        out: judge_corrupt_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    });
    assert!(corrupt_res.is_err(), "corrupt response must fail judge");
    let corrupt_report: JudgeReport = read_json_file(&judge_corrupt_dir.join(JUDGE_SUMMARY_FILE))?;
    assert_eq!(corrupt_report.status, JudgeStatus::CorruptTransport);

    // 4e. Stale response original_sha256 -> StaleOrIdentityMismatch.
    let mut stale_text = raw_ctrl.clone();
    if let Some(first_req) = parsed_req.cases.first() {
        let mut flipped = first_req.original_sha256.clone();
        let replacement = if flipped.starts_with('0') { '1' } else { '0' };
        flipped.replace_range(0..1, &replacement.to_string());
        stale_text = stale_text.replacen(&first_req.original_sha256, &flipped, 1);
    }
    let stale_path = tmp_root.join("stale-responses.jsonl");
    fs::write(&stale_path, stale_text)
        .map_err(|error| format!("cannot write stale responses: {error}"))?;
    let judge_stale_dir = tmp_root.join("judge-stale");
    let stale_res = run_judge(&JudgeArgs {
        baseline: fixture.baseline_dir.clone(),
        responses: stale_path,
        out: judge_stale_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    });
    assert!(stale_res.is_err(), "stale response must fail judge");
    let stale_report: JudgeReport = read_json_file(&judge_stale_dir.join(JUDGE_SUMMARY_FILE))?;
    assert_eq!(stale_report.status, JudgeStatus::StaleOrIdentityMismatch);

    // 4f. Mismatched runner SHA in snapshot -> BaselineBlocked (never Pass).
    let wrong_runner_dir = tmp_root.join("baseline-wrong-runner");
    copy_dir_recursive(&fixture.baseline_dir, &wrong_runner_dir)?;
    let mut wrong_meta: SnapshotMetadata = read_json_file(&wrong_runner_dir.join(SNAPSHOT_FILE))?;
    wrong_meta.runner_binary_sha256 = "0".repeat(64);
    wrong_meta.formatter_binary_sha256 = "0".repeat(64);
    let mut wrong_json = serde_json::to_string_pretty(&wrong_meta)
        .map_err(|error| format!("cannot serialize wrong metadata: {error}"))?;
    wrong_json.push('\n');
    fs::write(wrong_runner_dir.join(SNAPSHOT_FILE), wrong_json)
        .map_err(|error| format!("cannot write wrong snapshot.json: {error}"))?;
    let judge_blocked_dir = tmp_root.join("judge-blocked");
    let blocked_res = run_judge(&JudgeArgs {
        baseline: wrong_runner_dir.clone(),
        responses: ctrl_dir.clone(),
        out: judge_blocked_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    });
    assert!(
        blocked_res.is_err(),
        "mismatched runner SHA must block judge"
    );
    let blocked_report: JudgeReport = read_json_file(&judge_blocked_dir.join(JUDGE_SUMMARY_FILE))?;
    assert_eq!(blocked_report.status, JudgeStatus::BaselineBlocked);

    // 4g. Corrupt baseline manifest -> BaselineCorrupt.
    let corrupt_base_dir = tmp_root.join("baseline-corrupt");
    copy_dir_recursive(&fixture.baseline_dir, &corrupt_base_dir)?;
    fs::write(corrupt_base_dir.join(MANIFEST_FILE), "tampered\n")
        .map_err(|error| format!("cannot tamper manifest.jsonl: {error}"))?;
    let judge_bcorrupt_dir = tmp_root.join("judge-bcorrupt");
    let bcorrupt_res = run_judge(&JudgeArgs {
        baseline: corrupt_base_dir,
        responses: ctrl_dir,
        out: judge_bcorrupt_dir.clone(),
        requests: Some(ws_dir.join(REQUESTS_FILE)),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
        diff_max_bytes: DEFAULT_MAX_DIFF_BYTES,
        diff_max_lines: DEFAULT_MAX_DIFF_LINES,
    });
    assert!(bcorrupt_res.is_err(), "corrupt baseline must fail judge");
    let bcorrupt_report: JudgeReport =
        read_json_file(&judge_bcorrupt_dir.join(JUDGE_SUMMARY_FILE))?;
    assert_eq!(bcorrupt_report.status, JudgeStatus::BaselineCorrupt);

    // 5. self-check executes all 10 controls, baseline-fault checks, and live HIR mutation probe.
    let self_check_dir = tmp_root.join("self-check");
    let sc_report = run_self_check(&SelfCheckArgs {
        baseline: fixture.baseline_dir.clone(),
        out: self_check_dir.clone(),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
    })?;
    assert!(
        sc_report.passed,
        "self-check must pass: {:?}",
        sc_report.detail
    );
    assert!(sc_report.baseline_formatter_verified);
    assert_eq!(sc_report.controls.len(), ControlKind::ALL.len());
    for control in &sc_report.controls {
        assert!(
            control.passed,
            "control {} failed: {}",
            control.name, control.detail
        );
        assert_eq!(control.observed_category, control.expected_category);
    }
    let clean = sc_report
        .controls
        .iter()
        .find(|item| item.kind == ControlKind::Clean)
        .ok_or_else(|| "missing clean control".to_owned())?;
    assert_eq!(clean.expected_category, ExpectedFailureCategory::Pass);
    assert_eq!(sc_report.baseline_fault_checks.len(), 3);
    for fault in &sc_report.baseline_fault_checks {
        assert_eq!(fault.verdict, RunVerdict::BaselineBlocked);
        assert!(fault.passed);
    }
    let probe = sc_report
        .hir_probe
        .ok_or_else(|| "missing hir probe summary".to_owned())?;
    assert!(probe.passed);
    assert_eq!(probe.genuine_verdict, ProbeVerdict::PassedGenuineEmission);
    assert_eq!(
        probe.verbatim_echo_verdict,
        ProbeVerdict::RejectedSourceEcho
    );
    assert_eq!(
        probe.canonical_echo_verdict,
        ProbeVerdict::RejectedSourceEcho
    );
    assert_eq!(probe.wrong_value_verdict, ProbeVerdict::RejectedWrongValue);
    assert!(self_check_dir.join(SELF_CHECK_REPORT_FILE).is_file());
    assert!(self_check_dir.join(HIR_PROBE_REPORT_FILE).is_file());
    assert!(self_check_dir.join("suite/controls.json").is_file());

    // self-check fails closed on mismatched runner SHA baseline.
    let sc_blocked_dir = tmp_root.join("self-check-blocked");
    let sc_blocked = run_self_check(&SelfCheckArgs {
        baseline: wrong_runner_dir,
        out: sc_blocked_dir.clone(),
        cases_root: None,
        library_home: Some(fixture.library_home.clone()),
        repo_root: Some(fixture.repo_root.clone()),
    });
    assert!(
        sc_blocked.is_err(),
        "self-check must block mismatched runner"
    );
    assert!(sc_blocked_dir.join(SELF_CHECK_REPORT_FILE).is_file());

    // 6. coverage writes all 4 artifacts and preserves explicit blocked status.
    let cov_dir = tmp_root.join("coverage");
    let cov_res = run_coverage_cmd(&CoverageArgs {
        baseline: fixture.baseline_dir.clone(),
        out: cov_dir.clone(),
        observe_source_root: Some(fixture.repo_root.clone()),
        library_home: Some(fixture.library_home),
        require_inventory_docs: false,
    });
    assert!(
        cov_res.is_err(),
        "2-case baseline must report coverage blocked"
    );
    assert!(cov_dir.join(COVERAGE_ROWS_FILE).is_file());
    assert!(cov_dir.join(COVERAGE_SUMMARY_FILE).is_file());
    assert!(cov_dir.join(COVERAGE_SMOKE_FILE).is_file());
    assert!(cov_dir.join(COVERAGE_INDEX_FILE).is_file());
    let cov_summary: CoverageSummary = read_json_file(&cov_dir.join(COVERAGE_SUMMARY_FILE))?;
    assert_eq!(cov_summary.status, CoverageStatus::Blocked);
    assert_eq!(cov_summary.reconciled_once_count, 2);
    assert_eq!(cov_summary.expected_denominator, A6_CASE_COUNT);
    assert!(!cov_summary.blockers.is_empty());
    let index: Vec<SourceInventoryEntry> = read_json_file(&cov_dir.join(COVERAGE_INDEX_FILE))?;
    assert_eq!(index.len(), 6);
    assert_eq!(RowVerdict::Match.as_str(), "match");

    Ok(())
}

fn write_responses_to_file(
    request: &faber_corpus::native_roundtrip::protocol::BatchRequest,
    responses: &BatchResponseSet,
    path: &Path,
) -> Result<(), String> {
    let file =
        File::create(path).map_err(|error| format!("cannot create {}: {error}", path.display()))?;
    faber_corpus::native_roundtrip::protocol::write_batch_responses(request, responses, file)
}
