//! Unit and real-fixture roundtrip tests for `native_roundtrip::protocol`.
//!
//! Uses real `corpus/reference` files for manifest export, locale/section coverage, and Rust
//! reference control transport tests, and pure non-Faber placeholder data for negative wire and
//! boundary invariant checks (no embedded Faber source strings).

use super::{
    BatchCaseRequest, BatchRequest, BatchRequestEnd, BatchResponseEnd, BatchResponseSet,
    CONTEXT_SUBDIR, CandidateCaseResponse, CandidateOutcome, CandidateStage, INPUTS_SUBDIR,
    OUTPUT_SUBDIR, PROTOCOL_SCHEMA_VERSION, ProtocolLimits, ProviderInfo, REQUESTS_FILE,
    RawSectionBody, ResponseProvenance, SectionRoles, export_batch_workspace,
    export_batch_workspace_with_limits, export_reference_responses, read_batch_requests,
    read_batch_requests_with_limits, read_batch_responses, read_batch_responses_with_limits,
    read_verified_input_bytes, write_batch_requests, write_batch_requests_with_limits,
    write_batch_responses,
};
use crate::native_roundtrip::inventory::{InventoryEntry, run_inventory};
use crate::native_roundtrip::normalize::SectionEmitFlags;
use crate::native_roundtrip::outcome::NormalizationStatus;
use crate::native_roundtrip::reference::{RecordedDiagnostic, RecordedDiagnosticArg, RecordedSpan};
use crate::native_roundtrip::snapshot::{
    BaselineOptions, BaselineResultRow, RESULTS_FILE, capture_baseline, parse_jsonl,
};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

const REAL_FIXTURES: &[&str] = &[
    "corpus/reference/case/sections/program-and-tests.fab",
    "corpus/reference/case/sections/latin-sections.fab",
    "corpus/reference/case/sections/test-only-file.fab",
    "corpus/reference/case/tensor/host-tensor-test.fab",
    "corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn suite_path() -> PathBuf {
    repo_root().join("corpus/reference")
}

fn test_provider() -> ProviderInfo {
    ProviderInfo {
        name: "rust_reference".to_owned(),
        version: "1.47.0".to_owned(),
        revision: "0000000000000000000000000000000000000001".to_owned(),
        binary_sha256: Some("a".repeat(64)),
    }
}

fn load_real_manifest_entries() -> Result<(Vec<InventoryEntry>, String), String> {
    let mut entries = Vec::new();
    for rel in REAL_FIXTURES {
        let out = run_inventory(&suite_path(), Some(Path::new(rel)))?;
        assert_eq!(out.entries.len(), 1);
        let entry = out
            .entries
            .into_iter()
            .next()
            .ok_or_else(|| format!("missing inventory entry for {rel}"))?;
        entries.push(entry);
    }
    let mut manifest_bytes = Vec::new();
    for entry in &entries {
        let line = serde_json::to_vec(entry).map_err(|error| error.to_string())?;
        manifest_bytes.extend_from_slice(&line);
        manifest_bytes.push(b'\n');
    }
    Ok((entries, handroll::sha256_hex(&manifest_bytes)))
}

fn passing_flags() -> SectionEmitFlags {
    SectionEmitFlags {
        analysis_ran: true,
        generator_invoked: true,
        reanalysis_ran: true,
        reanalysis_passed: true,
    }
}

fn sample_error_diag() -> RecordedDiagnostic {
    RecordedDiagnostic {
        severity: "error".to_owned(),
        phase: "semantic".to_owned(),
        code: Some("E1145".to_owned()),
        diagnostic_id: Some("format_type_unsupported".to_owned()),
        issue: None,
        args: vec![RecordedDiagnosticArg {
            name: "subject".to_owned(),
            value: "bool".to_owned(),
        }],
        span: Some(RecordedSpan { start: 10, end: 14 }),
        line: Some(3),
    }
}

fn sample_request_batch() -> Result<BatchRequest, String> {
    let manifest_sha = "1".repeat(64);
    let context_sha = "2".repeat(64);
    let cases = vec![
        BatchCaseRequest {
            schema: PROTOCOL_SCHEMA_VERSION,
            case_id: "case/a.fab".to_owned(),
            logical_path: "corpus/reference/case/a.fab".to_owned(),
            original_sha256: "3".repeat(64),
            locale: "en".to_owned(),
            relative_input_path: "case/a.fab".to_owned(),
            library_context_sha256: context_sha.clone(),
            section_roles: SectionRoles {
                has_program: true,
                has_test_section: true,
                test_only: false,
            },
        },
        BatchCaseRequest {
            schema: PROTOCOL_SCHEMA_VERSION,
            case_id: "case/b.fab".to_owned(),
            logical_path: "corpus/reference/case/b.fab".to_owned(),
            original_sha256: "4".repeat(64),
            locale: "la".to_owned(),
            relative_input_path: "case/b.fab".to_owned(),
            library_context_sha256: context_sha.clone(),
            section_roles: SectionRoles {
                has_program: false,
                has_test_section: true,
                test_only: true,
            },
        },
    ];
    let batch_digest = super::compute_batch_digest(&cases);
    Ok(BatchRequest {
        end: BatchRequestEnd {
            schema: PROTOCOL_SCHEMA_VERSION,
            case_count: cases.len(),
            manifest_sha256: manifest_sha,
            library_context_sha256: context_sha,
            batch_digest,
        },
        cases,
    })
}

fn sample_response_for(case: &BatchCaseRequest, provider: &ProviderInfo) -> CandidateCaseResponse {
    let (program_flags, raw_program) = if case.section_roles.has_program {
        (
            Some(passing_flags()),
            Some(RawSectionBody::from_utf8("placeholder_prog\n".to_owned())),
        )
    } else {
        (None, None)
    };
    let (test_flags, raw_test) = if case.section_roles.has_test_section {
        (
            Some(passing_flags()),
            Some(RawSectionBody::from_utf8("placeholder_test\n".to_owned())),
        )
    } else {
        (None, None)
    };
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
            lane: Some("unit_worker".to_owned()),
        },
        outcome: CandidateOutcome::Emitted,
        stage: CandidateStage::Complete,
        program_flags,
        test_flags,
        raw_program,
        raw_test,
        source_diagnostics: Vec::new(),
        post_source_diagnostics: Vec::new(),
        reason: None,
    }
}

fn sample_response_set(request: &BatchRequest) -> BatchResponseSet {
    let provider = test_provider();
    let responses: Vec<CandidateCaseResponse> = request
        .cases
        .iter()
        .map(|case| sample_response_for(case, &provider))
        .collect();
    BatchResponseSet {
        end: BatchResponseEnd {
            schema: PROTOCOL_SCHEMA_VERSION,
            response_count: responses.len(),
            manifest_sha256: request.end.manifest_sha256.clone(),
            library_context_sha256: request.end.library_context_sha256.clone(),
            provider,
        },
        responses,
    }
}

fn create_synthetic_suite(
    root: &Path,
    file_rel: &str,
    contents: &[u8],
) -> Result<InventoryEntry, String> {
    fs::create_dir_all(root.join("cases")).map_err(|error| error.to_string())?;
    fs::write(
        root.join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .map_err(|error| error.to_string())?;
    let target = root.join("cases").join(file_rel);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(&target, contents).map_err(|error| error.to_string())?;
    Ok(InventoryEntry {
        schema: 1,
        path: format!("synthetic/cases/{file_rel}"),
        case_id: file_rel.to_owned(),
        input_sha256: handroll::sha256_hex(contents),
        locale: "en".to_owned(),
        sections: vec!["text".to_owned()],
        has_program: true,
        has_test_section: false,
        test_only: false,
        declared_diagnostic: Some("E0001".to_owned()),
        declared_diagnostics: vec!["E0002".to_owned()],
        reject_tokens: vec!["E0001".to_owned()],
        bound_target: Some("c".to_owned()),
        target_overrides: std::collections::BTreeMap::new(),
        category: Some("secret_category".to_owned()),
        domain: Some("secret_domain".to_owned()),
        check_only: true,
        no_expected: Some("secret_no_expected".to_owned()),
    })
}

fn create_synthetic_lib(lib_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(lib_dir).map_err(|error| error.to_string())?;
    fs::write(lib_dir.join("context.txt"), b"declared-context\n")
        .map_err(|error| error.to_string())?;
    Ok(())
}

#[test]
fn round_trips_real_manifest_in_reordered_batches_with_clean_export() -> Result<(), String> {
    let (entries, manifest_sha) = load_real_manifest_entries()?;
    let mut reversed = entries.clone();
    reversed.reverse();

    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let ws_forward = temp.path().join("ws-forward");
    let ws_reverse = temp.path().join("ws-reverse");
    let lib_home = repo_root().join("native");

    let exp_fwd = export_batch_workspace(
        &entries,
        &suite_path(),
        &lib_home,
        &ws_forward,
        &manifest_sha,
    )?;
    let exp_rev = export_batch_workspace(
        &reversed,
        &suite_path(),
        &lib_home,
        &ws_reverse,
        &manifest_sha,
    )?;

    // Order-independent batch digest and library context digest must match exactly.
    assert_eq!(
        exp_fwd.batch.end.batch_digest,
        exp_rev.batch.end.batch_digest
    );
    assert_eq!(
        exp_fwd.batch.end.library_context_sha256,
        exp_rev.batch.end.library_context_sha256
    );
    assert_eq!(exp_fwd.batch.cases.len(), REAL_FIXTURES.len());

    // Workspace must contain only clean inputs/, context/, empty output/, and requests.jsonl.
    assert!(ws_forward.join(INPUTS_SUBDIR).is_dir());
    assert!(ws_forward.join(CONTEXT_SUBDIR).is_dir());
    assert!(
        ws_forward
            .join(super::LOCALE_SUBDIR)
            .join("en/pack.toml")
            .is_file()
    );
    assert!(
        ws_forward
            .join(super::LOCALE_SUBDIR)
            .join("la/pack.toml")
            .is_file()
    );
    assert!(ws_forward.join(OUTPUT_SUBDIR).is_dir());
    assert!(ws_forward.join(REQUESTS_FILE).is_file());
    assert!(!ws_forward.join("corpus.toml").exists());
    assert!(!ws_forward.join("results.jsonl").exists());
    assert!(!ws_forward.join("snapshot.json").exists());
    assert!(!ws_forward.join("blobs").exists());
    let output_entries = fs::read_dir(&exp_fwd.output_dir)
        .map_err(|error| error.to_string())?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    assert!(output_entries.is_empty());

    // Requests must exclude all oracle metadata fields.
    let req_text = fs::read_to_string(&exp_fwd.requests_path).map_err(|error| error.to_string())?;
    for forbidden in [
        "reject_tokens",
        "declared_diagnostic",
        "declared_diagnostics",
        "target_overrides",
        "bound_target",
        "check_only",
        "no_expected",
        "text stdout",
        "expected",
        "canonical",
        "reconstructed",
        "judged",
    ] {
        assert!(
            !req_text.contains(forbidden),
            "requests.jsonl leaked oracle key/value '{forbidden}'"
        );
    }

    // Re-read requests from disk and confirm IDs + exact raw bytes survive clean export.
    let parsed = read_batch_requests(Cursor::new(req_text.as_bytes()))?;
    assert_eq!(parsed, exp_fwd.batch);
    let limits = ProtocolLimits::default();
    for (inv, case) in entries.iter().zip(parsed.cases.iter()) {
        assert_eq!(case.case_id, inv.case_id);
        assert_eq!(case.logical_path, inv.path);
        assert_eq!(case.original_sha256, inv.input_sha256);
        assert_eq!(case.locale, inv.locale);
        let original_bytes =
            fs::read(repo_root().join(&inv.path)).map_err(|error| error.to_string())?;
        let exported_bytes = read_verified_input_bytes(&exp_fwd.inputs_dir, case, &limits)?;
        assert_eq!(exported_bytes, original_bytes);
    }

    // Confirm workspace export refuses to overwrite existing directory.
    assert!(
        export_batch_workspace(
            &entries,
            &suite_path(),
            &lib_home,
            &ws_forward,
            &manifest_sha
        )
        .is_err()
    );

    Ok(())
}

#[test]
fn exports_real_rust_reference_control_for_locales_mixed_test_only_and_reject() -> Result<(), String>
{
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    let mut rows = Vec::new();
    let snap_dir = temp.path().join("snap-0");

    // Capture a real snapshot per fixture? Better: run capture_baseline once per fixture and
    // copy blobs into one combined snapshot dir to verify multi-row export in one batch.
    fs::create_dir_all(&snap_dir).map_err(|error| error.to_string())?;
    for (idx, rel) in REAL_FIXTURES.iter().enumerate() {
        let inv_out = run_inventory(&suite_path(), Some(Path::new(rel)))?;
        let inv = inv_out
            .entries
            .into_iter()
            .next()
            .ok_or_else(|| format!("missing inventory row for {rel}"))?;
        let case_snap = temp.path().join(format!("case-snap-{idx}"));
        capture_baseline(&BaselineOptions {
            suite: suite_path(),
            out_dir: case_snap.clone(),
            case_filter: Some(PathBuf::from(rel)),
            library_home: None,
            jobs: 1,
        })?;
        let result_bytes =
            fs::read(case_snap.join(RESULTS_FILE)).map_err(|error| error.to_string())?;
        let case_rows: Vec<BaselineResultRow> = parse_jsonl(&result_bytes, RESULTS_FILE)?;
        assert_eq!(case_rows.len(), 1);
        let row = case_rows
            .into_iter()
            .next()
            .ok_or_else(|| format!("missing baseline row for {rel}"))?;
        for blob in [row.raw_program.as_ref(), row.raw_test.as_ref()]
            .into_iter()
            .flatten()
        {
            let src = case_snap.join(&blob.blob);
            let dest = snap_dir.join(&blob.blob);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            fs::copy(&src, &dest).map_err(|error| error.to_string())?;
        }
        entries.push(inv);
        rows.push(row);
    }

    let manifest_sha = "a".repeat(64);
    let context_sha = "b".repeat(64);
    let mut reordered_entries = entries.clone();
    reordered_entries.reverse();
    let request = BatchRequest::from_inventory(&reordered_entries, &manifest_sha, &context_sha)?;
    let provider = test_provider();

    let mut exported = Vec::new();
    let summary = export_reference_responses(&request, &rows, &snap_dir, &provider, &mut exported)?;
    assert_eq!(summary.response_count, REAL_FIXTURES.len());
    assert_eq!(summary.counts_by_outcome.get("emitted").copied(), Some(4));
    assert_eq!(
        summary.counts_by_outcome.get("source_error").copied(),
        Some(1)
    );

    // Exported control stream must not leak judge/oracle keys or canonical/reconstructed data.
    let exported_text = std::str::from_utf8(&exported).map_err(|error| error.to_string())?;
    for forbidden in [
        "expected_reject_tokens",
        "reject_checks",
        "ignored_target_overrides",
        "\"canonical\"",
        "\"reconstructed\"",
        "\"judged\"",
        "\"message\"",
        "\"help\"",
    ] {
        assert!(
            !exported_text.contains(forbidden),
            "exported control stream leaked '{forbidden}'"
        );
    }

    // Re-read through the strict reader and verify sorted deterministic order + per-case payloads.
    let parsed = read_batch_responses(&request, Cursor::new(&exported))?;
    assert_eq!(parsed.responses.len(), REAL_FIXTURES.len());
    for pair in parsed.responses.windows(2) {
        assert!(pair[0].logical_path < pair[1].logical_path);
    }

    let by_path = |suffix: &str| {
        parsed
            .responses
            .iter()
            .find(|resp| resp.logical_path.ends_with(suffix))
    };

    let mixed_en = by_path("program-and-tests.fab")
        .ok_or_else(|| "missing program-and-tests.fab response".to_owned())?;
    assert_eq!(mixed_en.locale, "en");
    assert_eq!(mixed_en.outcome, CandidateOutcome::Emitted);
    assert!(mixed_en.raw_program.is_some());
    assert!(mixed_en.raw_test.is_some());
    assert!(
        mixed_en
            .program_flags
            .is_some_and(SectionEmitFlags::all_passed)
    );
    assert!(
        mixed_en
            .test_flags
            .is_some_and(SectionEmitFlags::all_passed)
    );

    let pos_la = by_path("latin-sections.fab")
        .ok_or_else(|| "missing latin-sections.fab response".to_owned())?;
    assert_eq!(pos_la.locale, "la");
    assert_eq!(pos_la.outcome, CandidateOutcome::Emitted);
    assert!(pos_la.raw_program.is_some());
    assert!(pos_la.raw_test.is_none());

    let test_only_en = by_path("test-only-file.fab")
        .ok_or_else(|| "missing test-only-file.fab response".to_owned())?;
    assert_eq!(test_only_en.locale, "en");
    assert_eq!(test_only_en.outcome, CandidateOutcome::Emitted);
    assert!(test_only_en.raw_program.is_none());
    assert!(test_only_en.program_flags.is_none());
    assert!(test_only_en.raw_test.is_some());
    assert!(
        test_only_en
            .test_flags
            .is_some_and(SectionEmitFlags::all_passed)
    );

    let test_only_la = by_path("host-tensor-test.fab")
        .ok_or_else(|| "missing host-tensor-test.fab response".to_owned())?;
    assert_eq!(test_only_la.locale, "la");
    assert_eq!(test_only_la.outcome, CandidateOutcome::Emitted);
    assert!(test_only_la.raw_program.is_none());
    assert!(test_only_la.raw_test.is_some());

    let reject_en = by_path("format-type-unsupported-reject.fab")
        .ok_or_else(|| "missing reject response".to_owned())?;
    assert_eq!(reject_en.locale, "en");
    assert_eq!(reject_en.outcome, CandidateOutcome::SourceError);
    assert!(reject_en.raw_program.is_none());
    assert!(reject_en.raw_test.is_none());
    assert!(!reject_en.source_diagnostics.is_empty());
    assert!(reject_en.post_source_diagnostics.is_empty());

    // Unsupported and failed control rows export cleanly without leaking judged.reason.
    let mut unsupported_row = rows[4].clone();
    unsupported_row.judged.source_diagnostics.clear();
    unsupported_row.judged.normalization_status = Some(NormalizationStatus::UnsupportedDocument);
    unsupported_row.judged.reason = Some("SECRET_JUDGE_ORACLE_REASON".to_owned());
    let mut unsupported_rows = rows.clone();
    unsupported_rows[4] = unsupported_row;
    let mut unsupported_buf = Vec::new();
    export_reference_responses(
        &request,
        &unsupported_rows,
        &snap_dir,
        &provider,
        &mut unsupported_buf,
    )?;
    let unsupported_text =
        std::str::from_utf8(&unsupported_buf).map_err(|error| error.to_string())?;
    assert!(!unsupported_text.contains("SECRET_JUDGE_ORACLE_REASON"));
    let parsed_unsupported = read_batch_responses(&request, Cursor::new(&unsupported_buf))?;
    let resp = parsed_unsupported
        .responses
        .iter()
        .find(|item| {
            item.logical_path
                .ends_with("format-type-unsupported-reject.fab")
        })
        .ok_or_else(|| "missing unsupported response".to_owned())?;
    assert_eq!(resp.outcome, CandidateOutcome::Unsupported);

    Ok(())
}

#[test]
fn rejects_malformed_incomplete_oversized_and_terminal_errors() -> Result<(), String> {
    let request = sample_request_batch()?;
    let mut req_bytes = Vec::new();
    write_batch_requests(&request, &mut req_bytes)?;

    // Incomplete write (missing trailing newline)
    let truncated = &req_bytes[..req_bytes.len() - 1];
    assert!(read_batch_requests(Cursor::new(truncated)).is_err());

    // Missing terminal record
    let lines: Vec<&[u8]> = req_bytes
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
        .collect();
    let mut no_end = Vec::new();
    for line in &lines[..lines.len() - 1] {
        no_end.extend_from_slice(line);
        no_end.push(b'\n');
    }
    assert!(read_batch_requests(Cursor::new(&no_end)).is_err());

    // Trailing record after terminal 'end'
    let mut trailing = req_bytes.clone();
    trailing.extend_from_slice(lines[0]);
    trailing.push(b'\n');
    assert!(read_batch_requests(Cursor::new(&trailing)).is_err());

    // Malformed JSON
    assert!(read_batch_requests(Cursor::new(b"{not-json\n")).is_err());

    // CRLF rejected
    let crlf = String::from_utf8(req_bytes.clone())
        .map_err(|error| error.to_string())?
        .replace('\n', "\r\n");
    assert!(read_batch_requests(Cursor::new(crlf.as_bytes())).is_err());

    // Oversized record rejected
    let small_limit = ProtocolLimits {
        max_record_bytes: 64,
        ..ProtocolLimits::default()
    };
    assert!(read_batch_requests_with_limits(Cursor::new(&req_bytes), &small_limit).is_err());
    assert!(write_batch_requests_with_limits(&request, Vec::new(), &small_limit).is_err());

    // Oversized batch count rejected
    let tiny_count = ProtocolLimits {
        max_batch_cases: 1,
        ..ProtocolLimits::default()
    };
    assert!(read_batch_requests_with_limits(Cursor::new(&req_bytes), &tiny_count).is_err());

    // Empty line rejected
    let mut with_blank = req_bytes.clone();
    with_blank.push(b'\n');
    assert!(read_batch_requests(Cursor::new(&with_blank)).is_err());

    // Extra/oracle field in request rejected
    let injected = String::from_utf8(req_bytes.clone())
        .map_err(|error| error.to_string())?
        .replace(
            "\"locale\":\"en\"",
            "\"locale\":\"en\",\"reject_tokens\":[\"E0001\"]",
        );
    assert!(read_batch_requests(Cursor::new(injected.as_bytes())).is_err());

    // Response terminal / count / digest / extra / duplicate / missing errors
    let resp_set = sample_response_set(&request);
    let mut resp_bytes = Vec::new();
    write_batch_responses(&request, &resp_set, &mut resp_bytes)?;
    assert!(read_batch_responses(&request, Cursor::new(&resp_bytes)).is_ok());

    // Missing trailing newline on response stream
    assert!(
        read_batch_responses(&request, Cursor::new(&resp_bytes[..resp_bytes.len() - 1])).is_err()
    );

    // Missing terminal record on response stream
    let resp_lines: Vec<&[u8]> = resp_bytes
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
        .collect();
    let mut resp_no_end = Vec::new();
    for line in &resp_lines[..resp_lines.len() - 1] {
        resp_no_end.extend_from_slice(line);
        resp_no_end.push(b'\n');
    }
    assert!(read_batch_responses(&request, Cursor::new(&resp_no_end)).is_err());

    // Reordered responses succeed and return sorted by logical_path
    let mut reversed_resp = Vec::new();
    reversed_resp.extend_from_slice(resp_lines[1]);
    reversed_resp.push(b'\n');
    reversed_resp.extend_from_slice(resp_lines[0]);
    reversed_resp.push(b'\n');
    reversed_resp.extend_from_slice(resp_lines[2]);
    reversed_resp.push(b'\n');
    let parsed_rev = read_batch_responses(&request, Cursor::new(&reversed_resp))?;
    assert_eq!(parsed_rev.responses[0].case_id, "case/a.fab");
    assert_eq!(parsed_rev.responses[1].case_id, "case/b.fab");

    // Duplicate response rejected
    let mut dup_resp = resp_set.clone();
    dup_resp.responses[1] = dup_resp.responses[0].clone();
    let mut dup_buf = Vec::new();
    assert!(write_batch_responses(&request, &dup_resp, &mut dup_buf).is_err());
    let mut dup_wire = Vec::new();
    dup_wire.extend_from_slice(resp_lines[0]);
    dup_wire.push(b'\n');
    dup_wire.extend_from_slice(resp_lines[0]);
    dup_wire.push(b'\n');
    dup_wire.extend_from_slice(resp_lines[2]);
    dup_wire.push(b'\n');
    assert!(read_batch_responses(&request, Cursor::new(&dup_wire)).is_err());

    // Missing response rejected
    let mut missing_resp = resp_set.clone();
    missing_resp.responses.pop();
    missing_resp.end.response_count = 1;
    let mut missing_buf = Vec::new();
    missing_buf.extend_from_slice(resp_lines[0]);
    missing_buf.push(b'\n');
    let end_line = serde_json::to_vec(&serde_json::json!({
        "kind": "end",
        "schema": PROTOCOL_SCHEMA_VERSION,
        "response_count": 1,
        "manifest_sha256": request.end.manifest_sha256,
        "library_context_sha256": request.end.library_context_sha256,
        "provider": missing_resp.end.provider,
    }))
    .map_err(|error| error.to_string())?;
    missing_buf.extend_from_slice(&end_line);
    missing_buf.push(b'\n');
    assert!(read_batch_responses(&request, Cursor::new(&missing_buf)).is_err());

    // Extra response not in request rejected
    let mut extra_case = request.cases[0].clone();
    extra_case.case_id = "case/extra.fab".to_owned();
    extra_case.logical_path = "corpus/reference/case/extra.fab".to_owned();
    let extra_resp = sample_response_for(&extra_case, &resp_set.end.provider);
    let mut extra_buf = Vec::new();
    for line in &resp_lines[..2] {
        extra_buf.extend_from_slice(line);
        extra_buf.push(b'\n');
    }
    let extra_val = serde_json::json!({
        "kind": "response",
        "schema": extra_resp.schema,
        "case_id": extra_resp.case_id,
        "logical_path": extra_resp.logical_path,
        "original_sha256": extra_resp.original_sha256,
        "locale": extra_resp.locale,
        "provider": extra_resp.provider,
        "provenance": extra_resp.provenance,
        "outcome": extra_resp.outcome,
        "stage": extra_resp.stage,
        "program_flags": extra_resp.program_flags,
        "raw_program": extra_resp.raw_program,
        "source_diagnostics": extra_resp.source_diagnostics,
        "post_source_diagnostics": extra_resp.post_source_diagnostics,
    });
    extra_buf.extend_from_slice(&serde_json::to_vec(&extra_val).map_err(|e| e.to_string())?);
    extra_buf.push(b'\n');
    let extra_end = serde_json::json!({
        "kind": "end",
        "schema": PROTOCOL_SCHEMA_VERSION,
        "response_count": 3,
        "manifest_sha256": request.end.manifest_sha256,
        "library_context_sha256": request.end.library_context_sha256,
        "provider": resp_set.end.provider,
    });
    extra_buf.extend_from_slice(&serde_json::to_vec(&extra_end).map_err(|e| e.to_string())?);
    extra_buf.push(b'\n');
    assert!(read_batch_responses(&request, Cursor::new(&extra_buf)).is_err());

    // Oversized body limit rejected
    let small_body = ProtocolLimits {
        max_body_bytes: 4,
        ..ProtocolLimits::default()
    };
    assert!(
        read_batch_responses_with_limits(&request, Cursor::new(&resp_bytes), &small_body).is_err()
    );

    Ok(())
}

#[test]
fn rejects_anti_cheat_oracle_passthrough_stale_and_flag_violations() -> Result<(), String> {
    let request = sample_request_batch()?;
    let base = sample_response_set(&request);

    // Stale original_sha256
    let mut stale = base.clone();
    stale.responses[0].original_sha256 = "f".repeat(64);
    assert!(write_batch_responses(&request, &stale, Vec::new()).is_err());

    // Stale library_context_sha256
    let mut stale_ctx = base.clone();
    stale_ctx.responses[0].provenance.library_context_sha256 = "e".repeat(64);
    assert!(write_batch_responses(&request, &stale_ctx, Vec::new()).is_err());

    // Locale mismatch
    let mut bad_locale = base.clone();
    bad_locale.responses[0].provenance.effective_locale = "la".to_owned();
    assert!(write_batch_responses(&request, &bad_locale, Vec::new()).is_err());

    // Provider mismatch
    let mut bad_provider = base.clone();
    bad_provider.responses[0].provider.revision = "other".to_owned();
    assert!(write_batch_responses(&request, &bad_provider, Vec::new()).is_err());

    // Substituted generator
    let mut sub = base.clone();
    sub.responses[0].provenance.generator_substituted = true;
    assert!(write_batch_responses(&request, &sub, Vec::new()).is_err());

    // Incomplete section flags on emitted
    let mut bad_flags = base.clone();
    bad_flags.responses[0].program_flags = Some(SectionEmitFlags {
        analysis_ran: true,
        generator_invoked: false,
        reanalysis_ran: true,
        reanalysis_passed: true,
    });
    assert!(write_batch_responses(&request, &bad_flags, Vec::new()).is_err());

    // Raw section framing passthrough ("+++ ...")
    let mut framed = base.clone();
    framed.responses[0].raw_program = Some(RawSectionBody::from_utf8("+++ toml\n".to_owned()));
    assert!(write_batch_responses(&request, &framed, Vec::new()).is_err());

    // Corrupted raw body digest
    let mut bad_sha = base.clone();
    if let Some(raw) = bad_sha.responses[0].raw_program.as_mut() {
        raw.sha256 = "0".repeat(64);
    }
    assert!(write_batch_responses(&request, &bad_sha, Vec::new()).is_err());

    // Non-program (test-only) case carrying raw_program
    let mut leak_prog = base.clone();
    leak_prog.responses[1].raw_program = Some(RawSectionBody::from_utf8("x\n".to_owned()));
    assert!(write_batch_responses(&request, &leak_prog, Vec::new()).is_err());

    // Emitted carrying reason
    let mut with_reason = base.clone();
    with_reason.responses[0].reason = Some("unexpected".to_owned());
    assert!(write_batch_responses(&request, &with_reason, Vec::new()).is_err());

    // SourceError without error diagnostic
    let mut se_no_diag = base.clone();
    se_no_diag.responses[0].outcome = CandidateOutcome::SourceError;
    se_no_diag.responses[0].stage = CandidateStage::SourceAnalysis;
    se_no_diag.responses[0].raw_program = None;
    se_no_diag.responses[0].raw_test = None;
    se_no_diag.responses[0].program_flags = None;
    se_no_diag.responses[0].test_flags = None;
    assert!(write_batch_responses(&request, &se_no_diag, Vec::new()).is_err());

    // Valid SourceError accepted; carrying raw body or post_source_diagnostics rejected
    let mut se_ok = se_no_diag.clone();
    se_ok.responses[0].source_diagnostics = vec![sample_error_diag()];
    assert!(write_batch_responses(&request, &se_ok, Vec::new()).is_ok());

    let mut se_with_post = se_ok.clone();
    se_with_post.responses[0].post_source_diagnostics = vec![sample_error_diag()];
    assert!(write_batch_responses(&request, &se_with_post, Vec::new()).is_err());

    let mut se_all_passed = se_ok.clone();
    se_all_passed.responses[0].program_flags = Some(passing_flags());
    se_all_passed.responses[0].test_flags = Some(passing_flags());
    assert!(write_batch_responses(&request, &se_all_passed, Vec::new()).is_err());

    // Unsupported missing reason or stage=complete
    let mut unsup = base.clone();
    unsup.responses[0].outcome = CandidateOutcome::Unsupported;
    unsup.responses[0].stage = CandidateStage::Complete;
    unsup.responses[0].raw_program = None;
    unsup.responses[0].raw_test = None;
    unsup.responses[0].reason = Some("unsupported construct".to_owned());
    assert!(write_batch_responses(&request, &unsup, Vec::new()).is_err());
    unsup.responses[0].stage = CandidateStage::Prepare;
    assert!(write_batch_responses(&request, &unsup, Vec::new()).is_ok());
    unsup.responses[0].reason = None;
    assert!(write_batch_responses(&request, &unsup, Vec::new()).is_err());

    // Failed without reason or diagnostic rejected; with reason accepted
    let mut failed = base.clone();
    failed.responses[0].outcome = CandidateOutcome::Failed;
    failed.responses[0].stage = CandidateStage::Emit;
    failed.responses[0].raw_program = None;
    failed.responses[0].raw_test = None;
    assert!(write_batch_responses(&request, &failed, Vec::new()).is_err());
    failed.responses[0].reason = Some("emitter crash".to_owned());
    assert!(write_batch_responses(&request, &failed, Vec::new()).is_ok());

    // Nested forbidden fields ("message", "expected", "extra") rejected on wire
    let mut valid_wire = Vec::new();
    write_batch_responses(&request, &se_ok, &mut valid_wire)?;
    let valid_text = String::from_utf8(valid_wire).map_err(|error| error.to_string())?;
    let with_message = valid_text.replace("\"line\":3", "\"line\":3,\"message\":\"prose\"");
    assert!(read_batch_responses(&request, Cursor::new(with_message.as_bytes())).is_err());
    let with_expected = valid_text.replace(
        "\"outcome\":\"source_error\"",
        "\"outcome\":\"source_error\",\"expected\":\"x\"",
    );
    assert!(read_batch_responses(&request, Cursor::new(with_expected.as_bytes())).is_err());
    let with_flag_extra = valid_text.replace(
        "\"reanalysis_passed\":true",
        "\"reanalysis_passed\":true,\"extra\":1",
    );
    assert!(read_batch_responses(&request, Cursor::new(with_flag_extra.as_bytes())).is_err());

    // Too many diagnostics rejected
    let diag_limit = ProtocolLimits {
        max_diagnostics_per_case: 0,
        ..ProtocolLimits::default()
    };
    let mut se_buf = Vec::new();
    write_batch_responses(&request, &se_ok, &mut se_buf)?;
    assert!(read_batch_responses_with_limits(&request, Cursor::new(&se_buf), &diag_limit).is_err());

    // Path traversal rejected in request batch
    let mut bad_path = request.clone();
    bad_path.cases[0].relative_input_path = "../escape.fab".to_owned();
    bad_path.end.batch_digest = super::compute_batch_digest(&bad_path.cases);
    assert!(write_batch_requests(&bad_path, Vec::new()).is_err());

    Ok(())
}

#[cfg(unix)]
#[test]
fn rejects_symlink_escapes_and_stale_inputs_during_export_and_read() -> Result<(), String> {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let outside_dir = temp.path().join("outside");
    fs::create_dir_all(&outside_dir).map_err(|error| error.to_string())?;
    let outside_file = outside_dir.join("secret.fab");
    fs::write(&outside_file, b"outside-secret\n").map_err(|error| error.to_string())?;

    let lib_dir = temp.path().join("lib");
    create_synthetic_lib(&lib_dir)?;

    // 1. Symlink escape in cases root rejected by export_batch_workspace
    let suite_escape = temp.path().join("suite-escape");
    fs::create_dir_all(suite_escape.join("cases")).map_err(|error| error.to_string())?;
    fs::write(
        suite_escape.join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    )
    .map_err(|error| error.to_string())?;
    symlink(&outside_file, suite_escape.join("cases/escape.fab"))
        .map_err(|error| error.to_string())?;
    let escape_entry = InventoryEntry {
        schema: 1,
        path: "synthetic/cases/escape.fab".to_owned(),
        case_id: "escape.fab".to_owned(),
        input_sha256: handroll::sha256_hex(b"outside-secret\n"),
        locale: "en".to_owned(),
        sections: Vec::new(),
        has_program: true,
        has_test_section: false,
        test_only: false,
        declared_diagnostic: None,
        declared_diagnostics: Vec::new(),
        reject_tokens: Vec::new(),
        bound_target: None,
        target_overrides: std::collections::BTreeMap::new(),
        category: None,
        domain: None,
        check_only: false,
        no_expected: None,
    };
    let manifest_sha = "0".repeat(64);
    assert!(
        export_batch_workspace(
            &[escape_entry],
            &suite_escape,
            &lib_dir,
            &temp.path().join("ws-case-escape"),
            &manifest_sha,
        )
        .is_err_and(|msg| msg.contains("symlink"))
    );

    // 2. Symlink escape in library home rejected
    let suite_ok = temp.path().join("suite-ok");
    let ok_entry = create_synthetic_suite(&suite_ok, "ok.fab", b"data-only\n")?;
    let lib_escape = temp.path().join("lib-escape");
    create_synthetic_lib(&lib_escape)?;
    symlink(&outside_file, lib_escape.join("leak.txt")).map_err(|error| error.to_string())?;
    assert!(
        export_batch_workspace(
            &[ok_entry.clone()],
            &suite_ok,
            &lib_escape,
            &temp.path().join("ws-lib-escape"),
            &manifest_sha,
        )
        .is_err_and(|msg| msg.contains("symlink"))
    );

    // 3. Stale input digest rejected
    let mut stale_entry = ok_entry.clone();
    stale_entry.input_sha256 = "f".repeat(64);
    assert!(
        export_batch_workspace(
            &[stale_entry],
            &suite_ok,
            &lib_dir,
            &temp.path().join("ws-stale"),
            &manifest_sha,
        )
        .is_err_and(|msg| msg.contains("stale"))
    );

    // 4. Oversized input file rejected
    let tiny_body = ProtocolLimits {
        max_body_bytes: 4,
        ..ProtocolLimits::default()
    };
    assert!(
        export_batch_workspace_with_limits(
            &[ok_entry.clone()],
            &suite_ok,
            &lib_dir,
            &temp.path().join("ws-big"),
            &manifest_sha,
            &tiny_body,
        )
        .is_err_and(|msg| msg.contains("max_body_bytes"))
    );

    // 5. Symlink escape inside inputs_root rejected by read_verified_input_bytes
    let exported = export_batch_workspace(
        &[ok_entry],
        &suite_ok,
        &lib_dir,
        &temp.path().join("ws-good"),
        &manifest_sha,
    )?;
    let input_path = exported.inputs_dir.join("ok.fab");
    fs::remove_file(&input_path).map_err(|error| error.to_string())?;
    symlink(&outside_file, &input_path).map_err(|error| error.to_string())?;
    assert!(
        read_verified_input_bytes(
            &exported.inputs_dir,
            &exported.batch.cases[0],
            &ProtocolLimits::default(),
        )
        .is_err_and(|msg| msg.contains("symlink"))
    );

    // 6. Symlink escape inside snapshot_dir rejected by export_reference_responses
    let snap_escape = temp.path().join("snap-escape");
    let blob_sha = handroll::sha256_hex(b"outside-secret\n");
    let blob_rel = format!("blobs/sha256/{}/{blob_sha}.fab", &blob_sha[..2]);
    let blob_abs = snap_escape.join(&blob_rel);
    if let Some(parent) = blob_abs.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    symlink(&outside_file, &blob_abs).map_err(|error| error.to_string())?;
    let single_req = BatchRequest::from_inventory(
        &[create_synthetic_suite(
            &temp.path().join("suite-blob-ref"),
            "blob.fab",
            b"data-only\n",
        )?],
        &manifest_sha,
        &"c".repeat(64),
    )?;
    let dummy_row = BaselineResultRow {
        schema: 1,
        path: single_req.cases[0].logical_path.clone(),
        case_id: single_req.cases[0].case_id.clone(),
        input_sha256: single_req.cases[0].original_sha256.clone(),
        locale: "en".to_owned(),
        has_program: true,
        has_test_section: false,
        test_only: false,
        program_flags: Some(passing_flags()),
        test_flags: None,
        raw_program: Some(crate::native_roundtrip::normalize::BlobRef {
            sha256: blob_sha,
            bytes: b"outside-secret\n".len(),
            blob: blob_rel,
        }),
        raw_test: None,
        reconstructed: None,
        canonical: None,
        canonical_program_reemitted: false,
        canonical_test_reemitted: false,
        section_warnings: Vec::new(),
        unknown_sections: Vec::new(),
        judged: crate::native_roundtrip::outcome::JudgedCaseOutcome {
            schema: 1,
            path: single_req.cases[0].logical_path.clone(),
            case_id: single_req.cases[0].case_id.clone(),
            input_sha256: single_req.cases[0].original_sha256.clone(),
            locale: "en".to_owned(),
            outcome: crate::native_roundtrip::outcome::OutcomeKind::Emitted,
            reason: None,
            refusal_class: None,
            reference_status: crate::native_roundtrip::reference::ReferenceStatus::Emitted,
            reference_stage: crate::native_roundtrip::reference::ReferenceStage::Complete,
            normalization_status: Some(NormalizationStatus::Succeeded),
            bound_target: None,
            expected_reject_tokens: Vec::new(),
            ignored_target_overrides: std::collections::BTreeMap::new(),
            reject_checks: Vec::new(),
            source_errors: Vec::new(),
            post_source_errors: Vec::new(),
            normalization_errors: Vec::new(),
            warnings: Vec::new(),
            source_diagnostics: Vec::new(),
            post_source_diagnostics: Vec::new(),
            normalization_diagnostics: Vec::new(),
        },
    };
    assert!(
        export_reference_responses(
            &single_req,
            &[dummy_row],
            &snap_escape,
            &test_provider(),
            Vec::new(),
        )
        .is_err_and(|msg| msg.contains("symlink"))
    );

    Ok(())
}

#[test]
fn validate_locale_accepts_bcp47_uppercase_subtags() -> Result<(), String> {
    let limits = ProtocolLimits::default();
    for locale in ["en", "la", "pt-BR", "th-TH", "zh-Hans", "zh-Hant"] {
        super::validate_locale(locale, &limits)?;
    }
    for invalid in ["", "en/la", "en la", "pt.BR"] {
        assert!(
            super::validate_locale(invalid, &limits).is_err(),
            "{invalid}"
        );
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn copy_and_hash_tree_uses_logical_paths_and_survives_symlink_cycles() -> Result<(), String> {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let src = temp.path().join("lib");
    let dest = temp.path().join("ctx");
    fs::create_dir_all(src.join("sub")).map_err(|error| error.to_string())?;
    fs::write(src.join("real.txt"), b"hello").map_err(|error| error.to_string())?;
    symlink(src.join("real.txt"), src.join("alias.txt")).map_err(|error| error.to_string())?;
    symlink(src.join("sub"), src.join("sub_alias")).map_err(|error| error.to_string())?;
    // Cycle back to root.
    symlink(&src, src.join("sub/cycle")).map_err(|error| error.to_string())?;

    let src_abs = fs::canonicalize(&src).map_err(|error| error.to_string())?;
    let copied_sha = super::copy_and_hash_tree(&src_abs, &dest, &ProtocolLimits::default())?;
    let dest_sha = crate::native_roundtrip::compare::hash_directory_tree(&dest)?;
    assert_eq!(copied_sha, dest_sha);
    assert!(dest.join("alias.txt").is_file());
    Ok(())
}

#[test]
fn mixed_section_source_error_allows_passing_program_when_test_section_failed() -> Result<(), String>
{
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let inv = create_synthetic_suite(temp.path(), "mixed.fab", b"data-only\n")?;
    let mut mixed_req = BatchRequest::from_inventory(&[inv], &"a".repeat(64), &"c".repeat(64))?;
    mixed_req.cases[0].section_roles = SectionRoles {
        has_program: true,
        has_test_section: true,
        test_only: false,
    };
    mixed_req.end.batch_digest = super::compute_batch_digest(&mixed_req.cases);

    let err_diag = RecordedDiagnostic {
        phase: "semantic".to_owned(),
        code: Some("E0999".to_owned()),
        diagnostic_id: None,
        severity: "error".to_owned(),
        issue: Some("test_section_failure".to_owned()),
        span: None,
        line: Some(1),
        args: Vec::new(),
    };
    let resp = CandidateCaseResponse {
        schema: PROTOCOL_SCHEMA_VERSION,
        case_id: mixed_req.cases[0].case_id.clone(),
        logical_path: mixed_req.cases[0].logical_path.clone(),
        original_sha256: mixed_req.cases[0].original_sha256.clone(),
        locale: mixed_req.cases[0].locale.clone(),
        provider: test_provider(),
        outcome: CandidateOutcome::SourceError,
        stage: CandidateStage::SourceAnalysis,
        provenance: ResponseProvenance {
            library_context_sha256: mixed_req.end.library_context_sha256.clone(),
            effective_locale: mixed_req.cases[0].locale.clone(),
            generator_substituted: false,
            lane: None,
        },
        program_flags: Some(passing_flags()),
        test_flags: None,
        raw_program: None,
        raw_test: None,
        source_diagnostics: vec![err_diag],
        post_source_diagnostics: Vec::new(),
        reason: None,
    };
    let set = BatchResponseSet {
        end: BatchResponseEnd {
            schema: PROTOCOL_SCHEMA_VERSION,
            response_count: 1,
            manifest_sha256: mixed_req.end.manifest_sha256.clone(),
            library_context_sha256: mixed_req.end.library_context_sha256.clone(),
            provider: test_provider(),
        },
        responses: vec![resp],
    };
    let mut buf = Vec::new();
    write_batch_responses(&mixed_req, &set, &mut buf)?;
    let parsed = read_batch_responses(&mixed_req, buf.as_slice())?;
    assert_eq!(parsed.responses.len(), 1);

    // If BOTH required sections claim all_passed, it must still be rejected.
    let mut both_pass = set;
    both_pass.responses[0].test_flags = Some(passing_flags());
    let mut buf2 = Vec::new();
    assert!(write_batch_responses(&mixed_req, &both_pass, &mut buf2).is_err());
    Ok(())
}
