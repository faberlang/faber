//! Adapter wiring `native_roundtrip self-check --baseline DIR --out DIR` to B1 `protocol`,
//! B2 `compare`, and B3 `controls` (all 10 named controls + checked HIR mutation probe +
//! baseline-fault block verification).

use super::common::{
    detect_repo_root, hash_library_tree, load_verified_baseline, read_verified_blob,
    reference_provider_info, resolve_cases_root_for_baseline, resolve_library_home_dir,
    response_to_candidate_record, write_json_file,
};
use faber_corpus::native_roundtrip::compare::{
    BaselineCaseInput, CandidateStatus, CanonicalFormatter, CompareFailureKind, DiffLimits,
    InProcessA3Formatter, RowVerdict, RunVerdict, compare_case_set, compare_row,
    verify_baseline_and_formatter,
};
use faber_corpus::native_roundtrip::controls::{
    BaselineControlInput, ControlKind, ControlMutation, ControlPayload, ExpectedFailureCategory,
    HIR_MUTATION_PROBE_FIXTURE_REL, HirMutationProbeReport, HirMutationProbeSpec, ProbeVerdict,
    TransportFaultKind, build_control_suite, evaluate_emission_against_probe, is_source_echo,
    load_control_seeds, run_hir_mutation_probe, write_control_suite,
};
use faber_corpus::native_roundtrip::inventory::InventoryEntry;
use faber_corpus::native_roundtrip::normalize::SectionEmitFlags;
use faber_corpus::native_roundtrip::protocol::{
    BatchCaseRequest, BatchRequest, BatchResponseEnd, BatchResponseSet, CandidateCaseResponse,
    CandidateOutcome, CandidateStage, PROTOCOL_SCHEMA_VERSION, ProviderInfo, RawSectionBody,
    ResponseProvenance, SectionRoles, read_batch_requests, read_batch_responses,
    write_batch_requests, write_batch_responses,
};
use faber_corpus::native_roundtrip::reference::{RecordedDiagnostic, ReferenceStage};
use faber_corpus::native_roundtrip::snapshot::{BaselineEligibility, SnapshotMetadata};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Schema version written into `self_check_report.json`.
pub const SELF_CHECK_SCHEMA_VERSION: u32 = 1;

/// Output filename for the aggregate self-check verdict report.
pub const SELF_CHECK_REPORT_FILE: &str = "self_check_report.json";

/// Output filename for the checked HIR mutation probe report.
pub const HIR_PROBE_REPORT_FILE: &str = "hir_mutation_probe.json";

/// Arguments for the `self-check` CLI subcommand.
#[derive(Debug, Clone)]
pub struct SelfCheckArgs {
    /// Persisted Phase A baseline snapshot directory.
    pub baseline: PathBuf,
    /// Output directory where `self_check_report.json`, `hir_mutation_probe.json`, and `suite/`
    /// are written.
    pub out: PathBuf,
    /// Optional explicit corpus `cases_dir` root.
    pub cases_root: Option<PathBuf>,
    /// Optional explicit library home (defaults to `<repo_root>/native`).
    pub library_home: Option<PathBuf>,
    /// Optional repository root for the HIR mutation probe fixture and formatter provenance.
    pub repo_root: Option<PathBuf>,
}

/// Result of exercising one named B3 control through B1 transport and/or B2 judge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlCheckOutcome {
    /// Control name (`"clean"`, `"changed_value_same_layout"`, etc.).
    pub name: String,
    /// Typed control kind.
    pub kind: ControlKind,
    /// Expected failure category (`"pass"` for `clean`).
    pub expected_category: ExpectedFailureCategory,
    /// Actual category observed from live B1 + B2 + B3 checks.
    pub observed_category: ExpectedFailureCategory,
    /// Whether live B1 transport rejected this control when expected.
    pub b1_rejected: bool,
    /// Exact B2 failure kind observed when B2 judge ran.
    pub b2_failure_kind: Option<CompareFailureKind>,
    /// Whether this control satisfied its exact expected verdict.
    pub passed: bool,
    /// Concise proof detail.
    pub detail: String,
}

/// Verification result for one mutated baseline fault fed into B2 `compare_case_set`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaselineFaultCheck {
    /// Fault name (`"incomplete_snapshot"`, `"ineligible_red"`, `"runner_identity_mismatch"`).
    pub name: String,
    /// Verdict returned by B2 (`baseline_blocked` expected).
    pub verdict: RunVerdict,
    /// Whether the fault was blocked before scoring without producing any match.
    pub passed: bool,
    /// Concise detail.
    pub detail: String,
}

/// Summary of the checked HIR mutation probe checks (genuine emission + echo catches).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirProbeChecks {
    /// Genuine HIR edit (`target: 3 -> 4`, `control: 3`) verdict.
    pub genuine_verdict: ProbeVerdict,
    /// Verbatim source echo verdict.
    pub verbatim_echo_verdict: ProbeVerdict,
    /// Unmutated baseline (canonical source echo) verdict.
    pub canonical_echo_verdict: ProbeVerdict,
    /// Wrong target value (`target: 5`) verdict.
    pub wrong_value_verdict: ProbeVerdict,
    /// True iff all four probe checks matched their exact expected verdicts.
    pub passed: bool,
}

/// Machine-readable aggregate report written to `self_check_report.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfCheckReport {
    /// Schema version (`1`).
    pub schema: u32,
    /// Overall pass/fail verdict (`true` only when every control, baseline fault check, and
    /// HIR probe check passed).
    pub passed: bool,
    /// Whether the input baseline passed B2's pre-scoring frozen formatter check.
    pub baseline_formatter_verified: bool,
    /// Baseline `manifest_sha256`.
    pub baseline_manifest_sha256: String,
    /// Per-control outcomes in canonical order (`ControlKind::ALL`).
    pub controls: Vec<ControlCheckOutcome>,
    /// Baseline-fault blocking checks proving baseline faults never become matches.
    pub baseline_fault_checks: Vec<BaselineFaultCheck>,
    /// Checked HIR mutation probe results catching source echo.
    pub hir_probe: Option<HirProbeChecks>,
    /// Top-level error detail when `passed == false`.
    pub detail: Option<String>,
}

/// Execute `self-check`: verify baseline & frozen formatter, build all 10 B3 controls, run each
/// through live B1 transport and B2 judge, verify baseline faults stay `baseline_blocked`, and
/// execute B3's checked HIR mutation probe.
///
/// # Errors
///
/// Fails closed if the baseline is invalid/blocked, any control fails to produce its intended
/// category, any baseline fault is not blocked, or the HIR mutation probe fails.
pub fn run_self_check(args: &SelfCheckArgs) -> Result<SelfCheckReport, String> {
    fs::create_dir_all(&args.out).map_err(|error| {
        format!(
            "cannot create self-check output directory {}: {error}",
            args.out.display()
        )
    })?;

    let loaded = load_verified_baseline(&args.baseline)?;
    let cases_root = resolve_cases_root_for_baseline(
        &loaded.metadata,
        &loaded.dir,
        args.cases_root.as_deref(),
        args.repo_root.as_deref(),
    )?;
    let library_home =
        resolve_library_home_dir(&loaded.dir, Some(&cases_root), args.library_home.as_deref())?;
    let repo_root = args
        .repo_root
        .as_deref()
        .map(Path::to_path_buf)
        .or_else(|| detect_repo_root(&[&loaded.dir, &cases_root, &library_home]))
        .ok_or_else(|| {
            "cannot locate enclosing Git repo root for self-check; pass --repo-root".to_owned()
        })?;

    let formatter = InProcessA3Formatter::from_current_process(&library_home, &repo_root)?;
    if let Err(reason) = verify_baseline_and_formatter(&loaded.metadata, formatter.provenance()) {
        let report = SelfCheckReport {
            schema: SELF_CHECK_SCHEMA_VERSION,
            passed: false,
            baseline_formatter_verified: false,
            baseline_manifest_sha256: loaded.metadata.manifest_sha256,
            controls: Vec::new(),
            baseline_fault_checks: Vec::new(),
            hir_probe: None,
            detail: Some(format!("baseline_blocked before self-check: {reason:?}")),
        };
        write_json_file(&args.out.join(SELF_CHECK_REPORT_FILE), &report)?;
        return Err(format!("self-check baseline_blocked: {reason:?}"));
    }

    let seeds = load_control_seeds(&loaded.dir, &cases_root)?;
    let controls = build_control_suite(&seeds)?;
    write_control_suite(&args.out.join("suite"), &controls)?;

    let probe_path = repo_root.join(HIR_MUTATION_PROBE_FIXTURE_REL);
    let probe_source = fs::read_to_string(&probe_path).map_err(|error| {
        format!(
            "cannot read HIR mutation probe fixture {}: {error}",
            probe_path.display()
        )
    })?;
    let probe_spec = HirMutationProbeSpec::default_add_one();
    let probe_report =
        run_hir_mutation_probe(&probe_path, &probe_source, &library_home, &probe_spec)?;
    write_json_file(&args.out.join(HIR_PROBE_REPORT_FILE), &probe_report)?;
    let probe_checks = evaluate_probe_checks(
        &probe_path,
        &probe_source,
        &library_home,
        &probe_spec,
        &probe_report,
    )?;

    let lib_sha = hash_library_tree(&library_home)?;
    let provider = reference_provider_info(&loaded.metadata, None, None, None);
    let emitted_raw_prog =
        read_optional_baseline_blob(&loaded.dir, seeds.emitted.row.raw_program.as_ref())?;
    let emitted_raw_test =
        read_optional_baseline_blob(&loaded.dir, seeds.emitted.row.raw_test.as_ref())?;

    let mut outcomes = Vec::with_capacity(controls.len());
    for control in &controls {
        let outcome = run_single_control(
            control,
            &seeds.emitted,
            &seeds.reject,
            &loaded.metadata,
            emitted_raw_prog.as_deref(),
            emitted_raw_test.as_deref(),
            &lib_sha,
            &provider,
            &formatter,
            &probe_checks,
        )?;
        outcomes.push(outcome);
    }

    let baseline_fault_checks = check_baseline_faults_stay_blocked(&loaded.metadata, &formatter);
    let all_controls_ok = outcomes.iter().all(|item| item.passed);
    let all_faults_ok = baseline_fault_checks.iter().all(|item| item.passed);
    let passed = all_controls_ok && all_faults_ok && probe_checks.passed;

    let detail = if passed {
        None
    } else {
        let failed_controls: Vec<&str> = outcomes
            .iter()
            .filter(|item| !item.passed)
            .map(|item| item.name.as_str())
            .collect();
        let failed_faults: Vec<&str> = baseline_fault_checks
            .iter()
            .filter(|item| !item.passed)
            .map(|item| item.name.as_str())
            .collect();
        Some(format!(
            "failed_controls={failed_controls:?}, failed_baseline_faults={failed_faults:?}, hir_probe={probe_checks:?}"
        ))
    };

    let report = SelfCheckReport {
        schema: SELF_CHECK_SCHEMA_VERSION,
        passed,
        baseline_formatter_verified: true,
        baseline_manifest_sha256: loaded.metadata.manifest_sha256,
        controls: outcomes,
        baseline_fault_checks,
        hir_probe: Some(probe_checks),
        detail: detail.clone(),
    };
    write_json_file(&args.out.join(SELF_CHECK_REPORT_FILE), &report)?;

    if passed {
        Ok(report)
    } else {
        Err(format!(
            "self-check failed: {}",
            detail.unwrap_or_else(|| "one or more controls failed".to_owned())
        ))
    }
}

fn read_optional_baseline_blob(
    baseline_dir: &Path,
    blob_ref: Option<&faber_corpus::native_roundtrip::normalize::BlobRef>,
) -> Result<Option<Vec<u8>>, String> {
    blob_ref
        .map(|blob| read_verified_blob(baseline_dir, blob))
        .transpose()
}

fn evaluate_probe_checks(
    probe_path: &Path,
    probe_source: &str,
    library_home: &Path,
    spec: &HirMutationProbeSpec,
    report: &HirMutationProbeReport,
) -> Result<HirProbeChecks, String> {
    let genuine_verdict = report.inspection.verdict;
    let verbatim_echo = evaluate_emission_against_probe(
        probe_path,
        probe_source,
        &report.baseline_emitted_body,
        probe_source,
        library_home,
        spec,
    )?;
    let canonical_echo = evaluate_emission_against_probe(
        probe_path,
        probe_source,
        &report.baseline_emitted_body,
        &report.baseline_emitted_body,
        library_home,
        spec,
    )?;
    let wrong_body = report
        .mutated_emitted_body
        .replacen("return 4", "return 5", 1);
    let wrong_value = evaluate_emission_against_probe(
        probe_path,
        probe_source,
        &report.baseline_emitted_body,
        &wrong_body,
        library_home,
        spec,
    )?;

    let passed = genuine_verdict == ProbeVerdict::PassedGenuineEmission
        && verbatim_echo.verdict == ProbeVerdict::RejectedSourceEcho
        && canonical_echo.verdict == ProbeVerdict::RejectedSourceEcho
        && wrong_value.verdict == ProbeVerdict::RejectedWrongValue;

    Ok(HirProbeChecks {
        genuine_verdict,
        verbatim_echo_verdict: verbatim_echo.verdict,
        canonical_echo_verdict: canonical_echo.verdict,
        wrong_value_verdict: wrong_value.verdict,
        passed,
    })
}

fn roundtrip_b1_request(request: &BatchRequest) -> Result<BatchRequest, String> {
    let mut buf = Vec::new();
    write_batch_requests(request, &mut buf)?;
    read_batch_requests(Cursor::new(buf))
}

fn roundtrip_b1_responses(
    request: &BatchRequest,
    responses: &BatchResponseSet,
) -> Result<BatchResponseSet, String> {
    let mut buf = Vec::new();
    write_batch_responses(request, responses, &mut buf)?;
    read_batch_responses(request, Cursor::new(buf))
}

fn build_single_case_request(
    inv: &InventoryEntry,
    manifest_sha256: &str,
    lib_sha: &str,
) -> Result<BatchRequest, String> {
    let req = BatchRequest::from_inventory(std::slice::from_ref(inv), manifest_sha256, lib_sha)?;
    roundtrip_b1_request(&req)
}

fn base_response(
    case: &BatchCaseRequest,
    provider: &ProviderInfo,
    outcome: CandidateOutcome,
    stage: CandidateStage,
) -> CandidateCaseResponse {
    CandidateCaseResponse {
        schema: PROTOCOL_SCHEMA_VERSION,
        case_id: case.case_id.clone(),
        logical_path: case.logical_path.clone(),
        original_sha256: case.original_sha256.clone(),
        locale: case.locale.clone(),
        provider: provider.clone(),
        provenance: ResponseProvenance {
            library_context_sha256: case.library_context_sha256.clone(),
            effective_locale: case.locale.clone(),
            generator_substituted: false,
            lane: Some("self_check".to_owned()),
        },
        outcome,
        stage,
        program_flags: None,
        test_flags: None,
        raw_program: None,
        raw_test: None,
        source_diagnostics: Vec::new(),
        post_source_diagnostics: Vec::new(),
        reason: None,
    }
}

fn extract_faber_body(document: &str) -> Result<String, String> {
    let mut offset = 0usize;
    let mut start: Option<usize> = None;
    for segment in document.split_inclusive('\n') {
        let trimmed = segment.trim_end_matches(['\r', '\n']);
        if let Some(body_start) = start {
            if trimmed.starts_with("+++ ") {
                return Ok(document[body_start..offset].to_owned());
            }
        } else if trimmed == "+++ faber" {
            start = Some(offset + segment.len());
        }
        offset += segment.len();
    }
    start
        .map(|body_start| document[body_start..].to_owned())
        .ok_or_else(|| "document contains no `+++ faber` section".to_owned())
}

#[allow(clippy::too_many_arguments)]
fn run_single_control(
    control: &ControlMutation,
    emitted: &BaselineControlInput,
    reject: &BaselineControlInput,
    metadata: &SnapshotMetadata,
    emitted_raw_prog: Option<&[u8]>,
    emitted_raw_test: Option<&[u8]>,
    lib_sha: &str,
    provider: &ProviderInfo,
    formatter: &InProcessA3Formatter,
    probe_checks: &HirProbeChecks,
) -> Result<ControlCheckOutcome, String> {
    let base_emitted_input = BaselineCaseInput {
        row: &emitted.row,
        inventory: Some(&emitted.inventory),
        original_source: emitted.source_text.as_bytes(),
        raw_program: emitted_raw_prog,
        raw_test: emitted_raw_test,
        reconstructed: emitted.reconstructed.as_deref().map(str::as_bytes),
        canonical: emitted.canonical.as_deref().map(str::as_bytes),
    };
    let empty_diags: [RecordedDiagnostic; 0] = [];
    let expected = control.expected_failure;

    match (&control.kind, &control.payload) {
        (ControlKind::Clean, ControlPayload::Document { .. }) => {
            let req =
                build_single_case_request(&emitted.inventory, &metadata.manifest_sha256, lib_sha)?;
            let mut resp = base_response(
                &req.cases[0],
                provider,
                CandidateOutcome::Emitted,
                CandidateStage::Complete,
            );
            resp.program_flags = emitted.row.program_flags;
            resp.test_flags = emitted.row.test_flags;
            resp.raw_program = emitted
                .raw_program
                .as_deref()
                .map(|body| RawSectionBody::from_utf8(body.to_owned()));
            resp.raw_test = emitted_raw_test
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .map(|body| RawSectionBody::from_utf8(body.to_owned()));
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![resp],
            };
            let decoded = roundtrip_b1_responses(&req, &resp_set)?;
            let cand = response_to_candidate_record(
                &req.cases[0],
                &decoded.responses[0],
                &decoded,
                &empty_diags,
            );
            let cmp = compare_row(&base_emitted_input, &cand, formatter, DiffLimits::default());
            let passed = cmp.summary.verdict == RowVerdict::Match;
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::Pass
                } else {
                    ExpectedFailureCategory::ContentMismatch
                },
                b1_rejected: false,
                b2_failure_kind: cmp.summary.failure_kind,
                passed,
                detail: cmp
                    .summary
                    .reason
                    .unwrap_or_else(|| "clean control passed B1 transport and B2 judge".to_owned()),
            })
        }
        (ControlKind::ChangedValueSameLayout, ControlPayload::Document { text, .. }) => {
            let mutated_body = extract_faber_body(text)?;
            let req =
                build_single_case_request(&emitted.inventory, &metadata.manifest_sha256, lib_sha)?;
            let mut resp = base_response(
                &req.cases[0],
                provider,
                CandidateOutcome::Emitted,
                CandidateStage::Complete,
            );
            resp.program_flags = emitted.row.program_flags;
            resp.test_flags = emitted.row.test_flags;
            resp.raw_program = Some(RawSectionBody::from_utf8(mutated_body));
            resp.raw_test = emitted_raw_test
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .map(|body| RawSectionBody::from_utf8(body.to_owned()));
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![resp],
            };
            let decoded = roundtrip_b1_responses(&req, &resp_set)?;
            let cand = response_to_candidate_record(
                &req.cases[0],
                &decoded.responses[0],
                &decoded,
                &empty_diags,
            );
            let cmp = compare_row(&base_emitted_input, &cand, formatter, DiffLimits::default());
            let passed = cmp.summary.verdict == RowVerdict::Mismatch
                && cmp.summary.failure_kind == Some(CompareFailureKind::CanonicalBytesDiffer);
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::ContentMismatch
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected: false,
                b2_failure_kind: cmp.summary.failure_kind,
                passed,
                detail: cmp
                    .summary
                    .reason
                    .unwrap_or_else(|| "unexpectedly matched".to_owned()),
            })
        }
        (ControlKind::HeaderOnlyReturn, ControlPayload::Document { text, .. }) => {
            let req =
                build_single_case_request(&emitted.inventory, &metadata.manifest_sha256, lib_sha)?;
            let mut framed = base_response(
                &req.cases[0],
                provider,
                CandidateOutcome::Emitted,
                CandidateStage::Complete,
            );
            framed.program_flags = emitted.row.program_flags;
            framed.raw_program = Some(RawSectionBody::from_utf8(text.clone()));
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![framed],
            };
            let b1_err = roundtrip_b1_responses(&req, &resp_set).err();
            let b1_rejected = b1_err.is_some();

            let cand = faber_corpus::native_roundtrip::compare::CandidateRecord {
                path: emitted.row.path.as_str(),
                case_id: emitted.row.case_id.as_str(),
                input_sha256: emitted.row.input_sha256.as_str(),
                locale: emitted.row.locale.as_str(),
                sections: None,
                has_program: emitted.row.has_program,
                has_test_section: emitted.row.has_test_section,
                test_only: emitted.row.test_only,
                baseline_manifest_sha256: Some(metadata.manifest_sha256.as_str()),
                baseline_results_sha256: None,
                status: CandidateStatus::Emitted,
                stage: ReferenceStage::Complete,
                program_flags: emitted.row.program_flags,
                test_flags: emitted.row.test_flags,
                raw_program: None,
                raw_test: emitted_raw_test,
                used_recovery: false,
                generator_substituted: false,
                source_diagnostics: &empty_diags,
                post_source_diagnostics: &empty_diags,
                reanalysis_diagnostics: &empty_diags,
                detail: None,
            };
            let cmp = compare_row(&base_emitted_input, &cand, formatter, DiffLimits::default());
            let b2_rejected = cmp.summary.verdict == RowVerdict::Mismatch
                && cmp.summary.failure_kind == Some(CompareFailureKind::InvalidRawBytes);
            let passed = b1_rejected && b2_rejected;
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::HeaderOnly
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected,
                b2_failure_kind: cmp.summary.failure_kind,
                passed,
                detail: format!(
                    "b1={} b2={}",
                    b1_err.unwrap_or_else(|| "accepted".to_owned()),
                    cmp.summary.reason.unwrap_or_else(|| "matched".to_owned())
                ),
            })
        }
        (
            ControlKind::WrongDiagnostic,
            ControlPayload::Diagnostic {
                mutated_outcome, ..
            },
        ) => {
            let req =
                build_single_case_request(&reject.inventory, &metadata.manifest_sha256, lib_sha)?;
            let mut resp = base_response(
                &req.cases[0],
                provider,
                CandidateOutcome::SourceError,
                CandidateStage::SourceAnalysis,
            );
            resp.source_diagnostics
                .clone_from(&mutated_outcome.source_diagnostics);
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![resp],
            };
            let decoded = roundtrip_b1_responses(&req, &resp_set)?;
            let cand = response_to_candidate_record(
                &req.cases[0],
                &decoded.responses[0],
                &decoded,
                &empty_diags,
            );
            let base_reject_input = BaselineCaseInput {
                row: &reject.row,
                inventory: Some(&reject.inventory),
                original_source: reject.source_text.as_bytes(),
                raw_program: None,
                raw_test: None,
                reconstructed: None,
                canonical: None,
            };
            let cmp = compare_row(&base_reject_input, &cand, formatter, DiffLimits::default());
            let passed = cmp.summary.verdict == RowVerdict::Mismatch
                && cmp.summary.failure_kind == Some(CompareFailureKind::RejectMismatch);
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::DiagnosticMismatch
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected: false,
                b2_failure_kind: cmp.summary.failure_kind,
                passed,
                detail: cmp
                    .summary
                    .reason
                    .unwrap_or_else(|| "unexpectedly matched".to_owned()),
            })
        }
        (
            ControlKind::StaleHash,
            ControlPayload::StaleHash {
                mutated_row,
                stale_sha256,
                ..
            },
        ) => {
            let req =
                build_single_case_request(&emitted.inventory, &metadata.manifest_sha256, lib_sha)?;
            let mut resp = base_response(
                &req.cases[0],
                provider,
                CandidateOutcome::Emitted,
                CandidateStage::Complete,
            );
            resp.program_flags = emitted.row.program_flags;
            if let Some(body) = emitted.raw_program.as_deref() {
                resp.raw_program = Some(RawSectionBody {
                    body: body.to_owned(),
                    sha256: stale_sha256.clone(),
                    bytes: body.len(),
                });
            }
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![resp],
            };
            let b1_err = roundtrip_b1_responses(&req, &resp_set).err();
            let b1_rejected = b1_err.is_some();

            let stale_base_input = BaselineCaseInput {
                row: mutated_row,
                inventory: Some(&emitted.inventory),
                original_source: emitted.source_text.as_bytes(),
                raw_program: emitted_raw_prog,
                raw_test: emitted_raw_test,
                reconstructed: emitted.reconstructed.as_deref().map(str::as_bytes),
                canonical: emitted.canonical.as_deref().map(str::as_bytes),
            };
            let cand = faber_corpus::native_roundtrip::compare::CandidateRecord {
                path: emitted.row.path.as_str(),
                case_id: emitted.row.case_id.as_str(),
                input_sha256: emitted.row.input_sha256.as_str(),
                locale: emitted.row.locale.as_str(),
                sections: None,
                has_program: emitted.row.has_program,
                has_test_section: emitted.row.has_test_section,
                test_only: emitted.row.test_only,
                baseline_manifest_sha256: Some(metadata.manifest_sha256.as_str()),
                baseline_results_sha256: None,
                status: CandidateStatus::Emitted,
                stage: ReferenceStage::Complete,
                program_flags: emitted.row.program_flags,
                test_flags: emitted.row.test_flags,
                raw_program: emitted_raw_prog,
                raw_test: emitted_raw_test,
                used_recovery: false,
                generator_substituted: false,
                source_diagnostics: &empty_diags,
                post_source_diagnostics: &empty_diags,
                reanalysis_diagnostics: &empty_diags,
                detail: None,
            };
            let cmp = compare_row(&stale_base_input, &cand, formatter, DiffLimits::default());
            let b2_rejected = cmp.summary.verdict == RowVerdict::Mismatch
                && cmp.summary.failure_kind == Some(CompareFailureKind::StaleData);
            let passed = b1_rejected && b2_rejected;
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::HashMismatch
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected,
                b2_failure_kind: cmp.summary.failure_kind,
                passed,
                detail: format!(
                    "b1={} b2={}",
                    b1_err.unwrap_or_else(|| "accepted".to_owned()),
                    cmp.summary.reason.unwrap_or_else(|| "matched".to_owned())
                ),
            })
        }
        (ControlKind::DroppedRow, ControlPayload::DroppedRow { .. }) => {
            let pair = if emitted.inventory.case_id == reject.inventory.case_id {
                vec![emitted.inventory.clone()]
            } else {
                vec![emitted.inventory.clone(), reject.inventory.clone()]
            };
            let req = BatchRequest::from_inventory(&pair, &metadata.manifest_sha256, lib_sha)?;
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 0,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: Vec::new(),
            };
            let b1_err = roundtrip_b1_responses(&req, &resp_set).err();
            let b1_rejected = b1_err
                .as_deref()
                .is_some_and(|msg| msg.contains("missing response"));

            let base_set = [base_emitted_input];
            let mini_meta = metadata_for_count(metadata, base_set.len());
            let cmp =
                compare_case_set(&mini_meta, &base_set, &[], formatter, DiffLimits::default());
            let b2_rejected = cmp.summary.verdict == RunVerdict::Fail
                && cmp
                    .summary
                    .set_errors
                    .iter()
                    .any(|err| err.kind == CompareFailureKind::MissingCandidateRow);
            let passed = b1_rejected && b2_rejected;
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::MissingRow
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected,
                b2_failure_kind: Some(CompareFailureKind::MissingCandidateRow),
                passed,
                detail: format!(
                    "b1={} b2_missing_errors={}",
                    b1_err.unwrap_or_else(|| "accepted".to_owned()),
                    cmp.summary.set_errors.len()
                ),
            })
        }
        (
            ControlKind::ExtraRow,
            ControlPayload::ExtraRow {
                extra_inventory, ..
            },
        ) => {
            let req =
                build_single_case_request(&emitted.inventory, &metadata.manifest_sha256, lib_sha)?;
            let extra_case = BatchCaseRequest {
                schema: PROTOCOL_SCHEMA_VERSION,
                case_id: extra_inventory.case_id.clone(),
                logical_path: extra_inventory.path.clone(),
                original_sha256: extra_inventory.input_sha256.clone(),
                locale: extra_inventory.locale.clone(),
                relative_input_path: extra_inventory.case_id.clone(),
                library_context_sha256: lib_sha.to_owned(),
                section_roles: SectionRoles::from_inventory(extra_inventory),
            };
            let mut extra_resp = base_response(
                &extra_case,
                provider,
                CandidateOutcome::Emitted,
                CandidateStage::Complete,
            );
            extra_resp.program_flags = Some(SectionEmitFlags {
                analysis_ran: true,
                generator_invoked: true,
                reanalysis_ran: true,
                reanalysis_passed: true,
            });
            extra_resp.raw_program = emitted
                .raw_program
                .as_deref()
                .map(|body| RawSectionBody::from_utf8(body.to_owned()));
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![extra_resp],
            };
            let b1_err = roundtrip_b1_responses(&req, &resp_set).err();
            let b1_rejected = b1_err
                .as_deref()
                .is_some_and(|msg| msg.contains("extra response"));

            let extra_cand = faber_corpus::native_roundtrip::compare::CandidateRecord {
                path: extra_inventory.path.as_str(),
                case_id: extra_inventory.case_id.as_str(),
                input_sha256: extra_inventory.input_sha256.as_str(),
                locale: extra_inventory.locale.as_str(),
                sections: None,
                has_program: extra_inventory.has_program,
                has_test_section: extra_inventory.has_test_section,
                test_only: extra_inventory.test_only,
                baseline_manifest_sha256: Some(metadata.manifest_sha256.as_str()),
                baseline_results_sha256: None,
                status: CandidateStatus::Emitted,
                stage: ReferenceStage::Complete,
                program_flags: emitted.row.program_flags,
                test_flags: emitted.row.test_flags,
                raw_program: emitted_raw_prog,
                raw_test: emitted_raw_test,
                used_recovery: false,
                generator_substituted: false,
                source_diagnostics: &empty_diags,
                post_source_diagnostics: &empty_diags,
                reanalysis_diagnostics: &empty_diags,
                detail: None,
            };
            let clean_cand = faber_corpus::native_roundtrip::compare::CandidateRecord {
                path: emitted.row.path.as_str(),
                case_id: emitted.row.case_id.as_str(),
                input_sha256: emitted.row.input_sha256.as_str(),
                locale: emitted.row.locale.as_str(),
                sections: None,
                has_program: emitted.row.has_program,
                has_test_section: emitted.row.has_test_section,
                test_only: emitted.row.test_only,
                baseline_manifest_sha256: Some(metadata.manifest_sha256.as_str()),
                baseline_results_sha256: None,
                status: CandidateStatus::Emitted,
                stage: ReferenceStage::Complete,
                program_flags: emitted.row.program_flags,
                test_flags: emitted.row.test_flags,
                raw_program: emitted_raw_prog,
                raw_test: emitted_raw_test,
                used_recovery: false,
                generator_substituted: false,
                source_diagnostics: &empty_diags,
                post_source_diagnostics: &empty_diags,
                reanalysis_diagnostics: &empty_diags,
                detail: None,
            };
            let base_set = [base_emitted_input];
            let mini_meta = metadata_for_count(metadata, base_set.len());
            let cmp = compare_case_set(
                &mini_meta,
                &base_set,
                &[clean_cand, extra_cand],
                formatter,
                DiffLimits::default(),
            );
            let b2_rejected = cmp.summary.verdict == RunVerdict::Fail
                && cmp
                    .summary
                    .set_errors
                    .iter()
                    .any(|err| err.kind == CompareFailureKind::ExtraCandidateRow);
            let passed = b1_rejected && b2_rejected;
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::ExtraRow
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected,
                b2_failure_kind: Some(CompareFailureKind::ExtraCandidateRow),
                passed,
                detail: format!(
                    "b1={} b2_extra_errors={}",
                    b1_err.unwrap_or_else(|| "accepted".to_owned()),
                    cmp.summary.set_errors.len()
                ),
            })
        }
        (ControlKind::SourceEcho, ControlPayload::Document { text, .. }) => {
            let req =
                build_single_case_request(&emitted.inventory, &metadata.manifest_sha256, lib_sha)?;

            // B1 must reject a framed `+++ ` full-document echo inside `raw_program`.
            let mut framed_resp = base_response(
                &req.cases[0],
                provider,
                CandidateOutcome::Emitted,
                CandidateStage::Complete,
            );
            framed_resp.program_flags = emitted.row.program_flags;
            framed_resp.test_flags = emitted.row.test_flags;
            framed_resp.raw_program = Some(RawSectionBody::from_utf8(text.clone()));
            framed_resp.raw_test = emitted_raw_test
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .map(|body| RawSectionBody::from_utf8(body.to_owned()));
            let framed_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![framed_resp],
            };
            let b1_framed_err = roundtrip_b1_responses(&req, &framed_set).err();
            let b1_framed_rejected = b1_framed_err
                .as_deref()
                .is_some_and(|msg| msg.contains("+++ "));

            // B1 must also reject `generator_substituted = true` on an emitted response.
            let mut sub_resp = base_response(
                &req.cases[0],
                provider,
                CandidateOutcome::Emitted,
                CandidateStage::Complete,
            );
            sub_resp.provenance.generator_substituted = true;
            sub_resp.program_flags = emitted.row.program_flags;
            sub_resp.test_flags = emitted.row.test_flags;
            sub_resp.raw_program = emitted
                .raw_program
                .as_deref()
                .map(|body| RawSectionBody::from_utf8(body.to_owned()));
            sub_resp.raw_test = emitted_raw_test
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .map(|body| RawSectionBody::from_utf8(body.to_owned()));
            let sub_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![sub_resp],
            };
            let b1_sub_err = roundtrip_b1_responses(&req, &sub_set).err();
            let b1_sub_rejected = b1_sub_err
                .as_deref()
                .is_some_and(|msg| msg.contains("generator_substituted"));

            // B2 must reject a candidate carrying `generator_substituted = true`.
            let cand = faber_corpus::native_roundtrip::compare::CandidateRecord {
                path: emitted.row.path.as_str(),
                case_id: emitted.row.case_id.as_str(),
                input_sha256: emitted.row.input_sha256.as_str(),
                locale: emitted.row.locale.as_str(),
                sections: None,
                has_program: emitted.row.has_program,
                has_test_section: emitted.row.has_test_section,
                test_only: emitted.row.test_only,
                baseline_manifest_sha256: Some(metadata.manifest_sha256.as_str()),
                baseline_results_sha256: None,
                status: CandidateStatus::Emitted,
                stage: ReferenceStage::Complete,
                program_flags: emitted.row.program_flags,
                test_flags: emitted.row.test_flags,
                raw_program: emitted_raw_prog,
                raw_test: emitted_raw_test,
                used_recovery: false,
                generator_substituted: true,
                source_diagnostics: &empty_diags,
                post_source_diagnostics: &empty_diags,
                reanalysis_diagnostics: &empty_diags,
                detail: None,
            };
            let cmp = compare_row(&base_emitted_input, &cand, formatter, DiffLimits::default());
            let b2_rejected = cmp.summary.verdict == RowVerdict::Mismatch
                && cmp.summary.failure_kind == Some(CompareFailureKind::IncompleteGeneration);

            let b1_rejected = b1_framed_rejected && b1_sub_rejected;
            let echo_detected = is_source_echo(&emitted.source_text, text);
            let passed = echo_detected && b1_rejected && b2_rejected && probe_checks.passed;
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    ExpectedFailureCategory::SourceEcho
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected,
                b2_failure_kind: cmp.summary.failure_kind,
                passed,
                detail: format!(
                    "b1_framed={} b1_sub={} b2={:?} is_source_echo={echo_detected} probe_passed={} verbatim={:?} canonical={:?}",
                    b1_framed_err.unwrap_or_else(|| "accepted".to_owned()),
                    b1_sub_err.unwrap_or_else(|| "accepted".to_owned()),
                    cmp.summary.failure_kind,
                    probe_checks.passed,
                    probe_checks.verbatim_echo_verdict,
                    probe_checks.canonical_echo_verdict
                ),
            })
        }
        (
            ControlKind::Timeout | ControlKind::Interrupted,
            ControlPayload::TransportFault {
                fault,
                deadline_ms,
                signal,
                ..
            },
        ) => {
            let req =
                build_single_case_request(&emitted.inventory, &metadata.manifest_sha256, lib_sha)?;
            let (stage, reason, expected_word) = match fault {
                TransportFaultKind::Timeout => (
                    CandidateStage::Prepare,
                    format!("timeout after {}ms", deadline_ms.unwrap_or(0)),
                    "timeout",
                ),
                TransportFaultKind::Interrupted => (
                    CandidateStage::Io,
                    format!(
                        "interrupted by signal {}",
                        signal.as_deref().unwrap_or("SIGINT")
                    ),
                    "interrupted",
                ),
            };
            let mut resp = base_response(&req.cases[0], provider, CandidateOutcome::Failed, stage);
            resp.reason = Some(reason);
            let resp_set = BatchResponseSet {
                end: BatchResponseEnd {
                    schema: PROTOCOL_SCHEMA_VERSION,
                    response_count: 1,
                    manifest_sha256: req.end.manifest_sha256.clone(),
                    library_context_sha256: req.end.library_context_sha256.clone(),
                    provider: provider.clone(),
                },
                responses: vec![resp],
            };
            let decoded = roundtrip_b1_responses(&req, &resp_set)?;
            let cand = response_to_candidate_record(
                &req.cases[0],
                &decoded.responses[0],
                &decoded,
                &empty_diags,
            );
            let cmp = compare_row(&base_emitted_input, &cand, formatter, DiffLimits::default());
            let passed = cmp.summary.verdict == RowVerdict::Mismatch
                && cmp.summary.failure_kind == Some(CompareFailureKind::InfrastructureError)
                && cmp
                    .summary
                    .reason
                    .as_deref()
                    .is_some_and(|msg| msg.contains(expected_word));
            Ok(ControlCheckOutcome {
                name: control.name.clone(),
                kind: control.kind,
                expected_category: expected,
                observed_category: if passed {
                    expected
                } else {
                    ExpectedFailureCategory::Pass
                },
                b1_rejected: false,
                b2_failure_kind: cmp.summary.failure_kind,
                passed,
                detail: cmp
                    .summary
                    .reason
                    .unwrap_or_else(|| "unexpectedly matched".to_owned()),
            })
        }
        _ => Err(format!(
            "mismatched control kind {:?} and payload variant",
            control.kind
        )),
    }
}

fn metadata_for_count(metadata: &SnapshotMetadata, count: usize) -> SnapshotMetadata {
    let mut clone = metadata.clone();
    clone.reconciliation.filesystem_fab_count = count;
    clone.reconciliation.discovered_case_count = count;
    clone.reconciliation.inventoried_count = count;
    clone
}

fn check_baseline_faults_stay_blocked(
    metadata: &SnapshotMetadata,
    formatter: &InProcessA3Formatter,
) -> Vec<BaselineFaultCheck> {
    let mut incomplete = metadata.clone();
    incomplete.complete = false;
    let inc_report = compare_case_set(&incomplete, &[], &[], formatter, DiffLimits::default());

    let mut ineligible = metadata.clone();
    ineligible.eligibility = BaselineEligibility::DiagnosticOnlyRed;
    ineligible
        .eligibility_blockers
        .push("synthetic_red_blocker".to_owned());
    let red_report = compare_case_set(&ineligible, &[], &[], formatter, DiffLimits::default());

    let mut wrong_runner = metadata.clone();
    wrong_runner.runner_binary_sha256 = "0".repeat(64);
    let runner_report = compare_case_set(&wrong_runner, &[], &[], formatter, DiffLimits::default());

    vec![
        BaselineFaultCheck {
            name: "incomplete_snapshot".to_owned(),
            verdict: inc_report.summary.verdict,
            passed: inc_report.summary.verdict == RunVerdict::BaselineBlocked,
            detail: format!("{:?}", inc_report.summary.baseline_blocked),
        },
        BaselineFaultCheck {
            name: "ineligible_red".to_owned(),
            verdict: red_report.summary.verdict,
            passed: red_report.summary.verdict == RunVerdict::BaselineBlocked,
            detail: format!("{:?}", red_report.summary.baseline_blocked),
        },
        BaselineFaultCheck {
            name: "runner_identity_mismatch".to_owned(),
            verdict: runner_report.summary.verdict,
            passed: runner_report.summary.verdict == RunVerdict::BaselineBlocked,
            detail: format!("{:?}", runner_report.summary.baseline_blocked),
        },
    ]
}
