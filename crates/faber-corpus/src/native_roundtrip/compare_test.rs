//! Real-fixture, diagnostic-multiset, set-integrity, and baseline-blocked tests for
//! `native_roundtrip::compare`.
//!
//! Uses real `corpus/reference` fixtures only (no embedded Faber source strings) and runs
//! completely independently of B1 transport records.

use super::{
    BaselineBlockedReason, BaselineCaseInput, CandidateRecord, CandidateStatus, CanonicalFormatter,
    CompareFailureKind, DiffLimits, FormatterProvenance, FormatterProviderKind,
    InProcessA3Formatter, PINNED_A6_FORMATTER_BINARY_SHA256, PINNED_A6_GIT_REVISION,
    PINNED_A6_RUNNER_BINARY_SHA256, REQUIRED_RAW_CANONICALIZER_CAPABILITY, RowVerdict, RunVerdict,
    UnavailablePinnedFormatter, compare_case_set, compare_row, compute_first_diff,
    verify_baseline_and_formatter,
};
use crate::native_roundtrip::inventory::{InventoryEntry, ReconciliationReport, run_inventory};
use crate::native_roundtrip::normalize::{
    BlobRef, SectionEmitFlags, canonicalize_document, emit_reference_sections_and_reconstruct,
};
use crate::native_roundtrip::outcome::{
    NormalizationOutcomeInput, NormalizationStatus, OutcomeKind, judge_case_outcome,
};
use crate::native_roundtrip::reference::{
    REFERENCE_SCHEMA_VERSION, RecordedDiagnostic, RecordedDiagnosticArg, RecordedSpan,
    ReferenceEntry, ReferenceStage, ReferenceStatus,
};
use crate::native_roundtrip::snapshot::{
    BaselineEligibility, BaselineResultRow, IN_PROCESS_FORMATTER_MODE, SNAPSHOT_SCHEMA_VERSION,
    SnapshotMetadata, SnapshotOptions, SnapshotPlatform,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn suite_path() -> PathBuf {
    repo_root().join("corpus/reference")
}

fn library_home() -> PathBuf {
    repo_root().join("native")
}

struct BuiltFixture {
    inventory: InventoryEntry,
    row: BaselineResultRow,
    original_source: Vec<u8>,
    raw_program: Option<Vec<u8>>,
    raw_test: Option<Vec<u8>>,
    reconstructed: Option<Vec<u8>>,
    canonical: Option<Vec<u8>>,
}

impl BuiltFixture {
    fn as_input(&self) -> BaselineCaseInput<'_> {
        BaselineCaseInput {
            row: &self.row,
            inventory: Some(&self.inventory),
            original_source: &self.original_source,
            raw_program: self.raw_program.as_deref(),
            raw_test: self.raw_test.as_deref(),
            reconstructed: self.reconstructed.as_deref(),
            canonical: self.canonical.as_deref(),
        }
    }

    fn matching_candidate<'a>(
        &'a self,
        raw_program: Option<&'a [u8]>,
        raw_test: Option<&'a [u8]>,
        source_diagnostics: &'a [RecordedDiagnostic],
        post_source_diagnostics: &'a [RecordedDiagnostic],
        reanalysis_diagnostics: &'a [RecordedDiagnostic],
    ) -> CandidateRecord<'a> {
        match self.row.judged.outcome {
            OutcomeKind::Emitted => CandidateRecord {
                path: &self.row.path,
                case_id: &self.row.case_id,
                input_sha256: &self.row.input_sha256,
                locale: &self.row.locale,
                sections: Some(&self.inventory.sections),
                has_program: self.row.has_program,
                has_test_section: self.row.has_test_section,
                test_only: self.row.test_only,
                baseline_manifest_sha256: None,
                baseline_results_sha256: None,
                status: CandidateStatus::Emitted,
                stage: ReferenceStage::Complete,
                program_flags: self.row.program_flags,
                test_flags: self.row.test_flags,
                raw_program,
                raw_test,
                used_recovery: false,
                generator_substituted: false,
                source_diagnostics,
                post_source_diagnostics,
                reanalysis_diagnostics,
                detail: None,
            },
            _ => CandidateRecord {
                path: &self.row.path,
                case_id: &self.row.case_id,
                input_sha256: &self.row.input_sha256,
                locale: &self.row.locale,
                sections: Some(&self.inventory.sections),
                has_program: self.row.has_program,
                has_test_section: self.row.has_test_section,
                test_only: self.row.test_only,
                baseline_manifest_sha256: None,
                baseline_results_sha256: None,
                status: CandidateStatus::Rejected,
                stage: self.row.judged.reference_stage,
                program_flags: None,
                test_flags: None,
                raw_program: None,
                raw_test: None,
                used_recovery: false,
                generator_substituted: false,
                source_diagnostics,
                post_source_diagnostics,
                reanalysis_diagnostics,
                detail: None,
            },
        }
    }
}

fn make_blob_ref(bytes: &[u8]) -> BlobRef {
    let sha256 = handroll::sha256_hex(bytes);
    let prefix = sha256.get(..2).unwrap_or("00");
    BlobRef {
        blob: format!("blobs/sha256/{prefix}/{sha256}.fab"),
        bytes: bytes.len(),
        sha256,
    }
}

fn build_fixture(case_rel: &str) -> Result<BuiltFixture, String> {
    let suite = suite_path();
    let lib = library_home();
    let inv_out = run_inventory(&suite, Some(Path::new(case_rel)))?;
    let inv = inv_out
        .entries
        .first()
        .cloned()
        .ok_or_else(|| format!("missing inventory row for {case_rel}"))?;
    let abs_path = repo_root().join(&inv.path);
    let original_source = fs::read(&abs_path).map_err(|err| err.to_string())?;
    let source_str = std::str::from_utf8(&original_source).map_err(|err| err.to_string())?;

    match emit_reference_sections_and_reconstruct(&abs_path, source_str, &lib) {
        Ok(reconstructed) => {
            let raw_program = reconstructed.raw_program.map(String::into_bytes);
            let raw_test = reconstructed.raw_test.map(String::into_bytes);
            let recon_bytes = reconstructed.reconstructed.as_bytes().to_vec();
            let raw_prog_ref = raw_program.as_deref().map(make_blob_ref);
            let raw_test_ref = raw_test.as_deref().map(make_blob_ref);
            let recon_ref = make_blob_ref(&recon_bytes);

            let canon = canonicalize_document(&abs_path, &reconstructed.reconstructed, &lib)
                .map_err(|err| format!("{case_rel}: canonicalize failed: {err:?}"))?;
            let canon_bytes = canon.document.as_bytes().to_vec();
            let canon_ref = make_blob_ref(&canon_bytes);

            let reference = if inv.test_only {
                ReferenceEntry {
                    schema: REFERENCE_SCHEMA_VERSION,
                    path: inv.path.clone(),
                    case_id: inv.case_id.clone(),
                    input_sha256: inv.input_sha256.clone(),
                    locale: inv.locale.clone(),
                    has_program: inv.has_program,
                    has_test_section: inv.has_test_section,
                    test_only: true,
                    status: ReferenceStatus::TestOnlyDeferred,
                    stage: ReferenceStage::TestOnly,
                    analysis_ran: false,
                    generator_invoked: false,
                    generator_substituted: false,
                    reanalysis_ran: false,
                    reanalysis_passed: false,
                    source_body_sha256: None,
                    raw_program_sha256: None,
                    raw_program_bytes: None,
                    raw_program_blob: None,
                    body_changed_from_source: None,
                    source_diagnostics: reconstructed.source_diagnostics,
                    post_source_diagnostics: reconstructed.post_source_diagnostics,
                    reanalysis_diagnostics: Vec::new(),
                }
            } else {
                let flags = reconstructed
                    .program_flags
                    .unwrap_or(SectionEmitFlags::NONE);
                ReferenceEntry {
                    schema: REFERENCE_SCHEMA_VERSION,
                    path: inv.path.clone(),
                    case_id: inv.case_id.clone(),
                    input_sha256: inv.input_sha256.clone(),
                    locale: inv.locale.clone(),
                    has_program: inv.has_program,
                    has_test_section: inv.has_test_section,
                    test_only: false,
                    status: ReferenceStatus::Emitted,
                    stage: ReferenceStage::Complete,
                    analysis_ran: flags.analysis_ran,
                    generator_invoked: flags.generator_invoked,
                    generator_substituted: false,
                    reanalysis_ran: flags.reanalysis_ran,
                    reanalysis_passed: flags.reanalysis_passed,
                    source_body_sha256: None,
                    raw_program_sha256: raw_prog_ref.as_ref().map(|r| r.sha256.clone()),
                    raw_program_bytes: raw_prog_ref.as_ref().map(|r| r.bytes),
                    raw_program_blob: raw_prog_ref.as_ref().map(|r| r.blob.clone()),
                    body_changed_from_source: Some(true),
                    source_diagnostics: reconstructed.source_diagnostics,
                    post_source_diagnostics: reconstructed.post_source_diagnostics,
                    reanalysis_diagnostics: Vec::new(),
                }
            };
            let norm = NormalizationOutcomeInput {
                status: NormalizationStatus::Succeeded,
                stage: "canonicalize".to_owned(),
                reason: None,
                diagnostics: Vec::new(),
            };
            let judged = judge_case_outcome(&inv, &reference, Some(&norm));
            assert_eq!(
                judged.outcome,
                OutcomeKind::Emitted,
                "{case_rel}: expected emitted"
            );
            let row = BaselineResultRow {
                schema: SNAPSHOT_SCHEMA_VERSION,
                path: inv.path.clone(),
                case_id: inv.case_id.clone(),
                input_sha256: inv.input_sha256.clone(),
                locale: inv.locale.clone(),
                has_program: inv.has_program,
                has_test_section: inv.has_test_section,
                test_only: inv.test_only,
                program_flags: reconstructed.program_flags,
                test_flags: reconstructed.test_flags,
                raw_program: raw_prog_ref,
                raw_test: raw_test_ref,
                reconstructed: Some(recon_ref),
                canonical: Some(canon_ref),
                canonical_program_reemitted: canon.program_reemitted,
                canonical_test_reemitted: canon.test_reemitted,
                section_warnings: reconstructed.warnings,
                unknown_sections: reconstructed.unknown_sections,
                judged,
            };
            Ok(BuiltFixture {
                inventory: inv,
                row,
                original_source,
                raw_program,
                raw_test,
                reconstructed: Some(recon_bytes),
                canonical: Some(canon_bytes),
            })
        }
        Err(failure) => {
            let reference = ReferenceEntry {
                schema: REFERENCE_SCHEMA_VERSION,
                path: inv.path.clone(),
                case_id: inv.case_id.clone(),
                input_sha256: inv.input_sha256.clone(),
                locale: inv.locale.clone(),
                has_program: inv.has_program,
                has_test_section: inv.has_test_section,
                test_only: inv.test_only,
                status: ReferenceStatus::Failed,
                stage: ReferenceStage::SourceAnalysis,
                analysis_ran: true,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                source_body_sha256: None,
                raw_program_sha256: None,
                raw_program_bytes: None,
                raw_program_blob: None,
                body_changed_from_source: None,
                source_diagnostics: failure.source_diagnostics,
                post_source_diagnostics: failure.post_source_diagnostics,
                reanalysis_diagnostics: Vec::new(),
            };
            let judged = judge_case_outcome(&inv, &reference, None);
            assert_eq!(
                judged.outcome,
                OutcomeKind::ExpectedReject,
                "{case_rel}: expected reject"
            );
            let row = BaselineResultRow {
                schema: SNAPSHOT_SCHEMA_VERSION,
                path: inv.path.clone(),
                case_id: inv.case_id.clone(),
                input_sha256: inv.input_sha256.clone(),
                locale: inv.locale.clone(),
                has_program: inv.has_program,
                has_test_section: inv.has_test_section,
                test_only: inv.test_only,
                program_flags: failure.program_flags,
                test_flags: failure.test_flags,
                raw_program: None,
                raw_test: None,
                reconstructed: None,
                canonical: None,
                canonical_program_reemitted: false,
                canonical_test_reemitted: false,
                section_warnings: Vec::new(),
                unknown_sections: Vec::new(),
                judged,
            };
            Ok(BuiltFixture {
                inventory: inv,
                row,
                original_source,
                raw_program: None,
                raw_test: None,
                reconstructed: None,
                canonical: None,
            })
        }
    }
}

fn eligible_metadata_for(
    provider: &FormatterProvenance,
    fixtures: &[&BuiltFixture],
) -> SnapshotMetadata {
    let mut counts_by_outcome = BTreeMap::new();
    let mut counts_by_locale = BTreeMap::new();
    let mut counts_by_stage = BTreeMap::new();
    let mut with_test = 0usize;
    let mut test_only = 0usize;
    for fix in fixtures {
        *counts_by_outcome
            .entry(fix.row.judged.outcome.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_locale.entry(fix.row.locale.clone()).or_insert(0) += 1;
        *counts_by_stage
            .entry(fix.row.judged.reference_stage.as_str().to_owned())
            .or_insert(0) += 1;
        if fix.row.has_test_section {
            with_test += 1;
        }
        if fix.row.test_only {
            test_only += 1;
        }
    }
    let count = fixtures.len();
    SnapshotMetadata {
        schema: SNAPSHOT_SCHEMA_VERSION,
        complete: true,
        git_revision: PINNED_A6_GIT_REVISION.to_owned(),
        git_dirty: false,
        suite: "corpus/reference".to_owned(),
        suite_revision: "83cf3bf98f0007877a9ad698d3282a9776d0bb65".to_owned(),
        case_filter: None,
        runner_binary_sha256: provider.runner_binary_sha256.clone(),
        formatter_binary_sha256: provider.formatter_binary_sha256.clone(),
        cargo_features: provider.cargo_features.clone(),
        bootstrap_pin_sha256: provider.bootstrap_pin_sha256.clone(),
        bootstrap_pin_version: Some("1.42.0".to_owned()),
        toolchain: "rustc test".to_owned(),
        platform: SnapshotPlatform {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
        },
        locale_content_sha256: provider.locale_content_sha256.clone(),
        library_home: "native".to_owned(),
        library_content_sha256: provider.library_content_sha256.clone(),
        options: provider.options.clone(),
        manifest_sha256: "a".repeat(64),
        results_sha256: "b".repeat(64),
        canonical_corpus_sha256: "c".repeat(64),
        reconciliation: ReconciliationReport {
            schema: 1,
            suite: "corpus/reference".to_owned(),
            case_filter: None,
            filesystem_fab_count: count,
            discovered_case_count: count,
            inventoried_count: count,
            counts_by_locale: counts_by_locale.clone(),
            with_test_section_count: with_test,
            test_only_count: test_only,
            discrepancies: Vec::new(),
        },
        counts_by_outcome,
        counts_by_locale,
        counts_by_stage,
        eligibility: BaselineEligibility::EligibleGreen,
        eligibility_blockers: Vec::new(),
    }
}

fn published_a6_metadata() -> SnapshotMetadata {
    let default_features = vec![
        "device",
        "device-runtime",
        "hir-faber",
        "hir-fhir",
        "kir",
        "mir-clif",
        "mir-metal",
        "prebuilt-clif-runtime",
        "run",
        "test-device",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    SnapshotMetadata {
        schema: SNAPSHOT_SCHEMA_VERSION,
        complete: true,
        git_revision: PINNED_A6_GIT_REVISION.to_owned(),
        git_dirty: false,
        suite: "corpus/reference".to_owned(),
        suite_revision: "83cf3bf98f0007877a9ad698d3282a9776d0bb65".to_owned(),
        case_filter: None,
        runner_binary_sha256: PINNED_A6_RUNNER_BINARY_SHA256.to_owned(),
        formatter_binary_sha256: PINNED_A6_FORMATTER_BINARY_SHA256.to_owned(),
        cargo_features: default_features,
        bootstrap_pin_sha256: "5b9b1e1e257826296681f88dec457e6d83c469a65efa5a467b879be4020088e8"
            .to_owned(),
        bootstrap_pin_version: Some("1.42.0".to_owned()),
        toolchain: "rustc 1.99.1".to_owned(),
        platform: SnapshotPlatform {
            os: "macos".to_owned(),
            arch: "aarch64".to_owned(),
        },
        locale_content_sha256: "abed1bc0cc6c1cd0d93f27b4a76eb6ed803e6a0f73ca48c3d17ad1a61bb98e14"
            .to_owned(),
        library_home: "native".to_owned(),
        library_content_sha256: "f76ba0455dfa91ad629a2d08682b4bbc81a6008935e5348843b868ab43b63c32"
            .to_owned(),
        options: SnapshotOptions::canonical_default(),
        manifest_sha256: "173bab697abb66690a1893534214b6d63d117ec4d5931182a8fd9e9ba524c374"
            .to_owned(),
        results_sha256: "89355e7e43f89fedf62504c6200b7ce8831f1abcb9fb141776f55377c9ee5801"
            .to_owned(),
        canonical_corpus_sha256: "27dcfc82bd1833320567b5aad36d7cd0283d6d3d8a6254b88022becc243dfe32"
            .to_owned(),
        reconciliation: ReconciliationReport {
            schema: 1,
            suite: "corpus/reference".to_owned(),
            case_filter: None,
            filesystem_fab_count: 2344,
            discovered_case_count: 2344,
            inventoried_count: 2344,
            counts_by_locale: BTreeMap::from([("en".to_owned(), 2089), ("la".to_owned(), 255)]),
            with_test_section_count: 8,
            test_only_count: 4,
            discrepancies: Vec::new(),
        },
        counts_by_outcome: BTreeMap::from([
            ("emitted".to_owned(), 1460),
            ("expected_reject".to_owned(), 884),
        ]),
        counts_by_locale: BTreeMap::from([("en".to_owned(), 2089), ("la".to_owned(), 255)]),
        counts_by_stage: BTreeMap::from([
            ("complete".to_owned(), 1456),
            ("prepare".to_owned(), 1),
            ("source_analysis".to_owned(), 883),
            ("test_only".to_owned(), 4),
        ]),
        eligibility: BaselineEligibility::EligibleGreen,
        eligibility_blockers: Vec::new(),
    }
}

fn live_formatter() -> Result<InProcessA3Formatter, String> {
    InProcessA3Formatter::from_current_process(&library_home(), &repo_root())
}

#[test]
fn equivalent_layout_matches_and_changed_literal_fails_with_bounded_diff() -> Result<(), String> {
    let fixture = build_fixture("corpus/reference/case/sections/program-and-tests.fab")?;
    let formatter = live_formatter()?;
    let ref_prog = std::str::from_utf8(
        fixture
            .raw_program
            .as_deref()
            .ok_or_else(|| "missing raw program".to_owned())?,
    )
    .map_err(|err| err.to_string())?;
    let ref_test = std::str::from_utf8(
        fixture
            .raw_test
            .as_deref()
            .ok_or_else(|| "missing raw test".to_owned())?,
    )
    .map_err(|err| err.to_string())?;

    // Equivalent layout: insert blank lines and extra horizontal spacing outside tokens.
    let layout_prog = format!("\n\n{ref_prog}\n\n").replace(" * ", "   *   ");
    let layout_test = format!("\n{ref_test}\n\n").replace(" ≡ ", "  ≡  ");
    let equiv = fixture.matching_candidate(
        Some(layout_prog.as_bytes()),
        Some(layout_test.as_bytes()),
        &[],
        &[],
        &[],
    );
    let ok = compare_row(
        &fixture.as_input(),
        &equiv,
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(
        ok.summary.verdict,
        RowVerdict::Match,
        "{:?}",
        ok.summary.reason
    );
    assert!(ok.summary.failure_kind.is_none());
    assert!(ok.summary.diff.is_none());
    assert!(ok.raw_artifacts.ref_canonical.is_some());
    assert!(ok.raw_artifacts.cand_canonical.is_some());
    assert_eq!(
        ok.raw_artifacts.ref_canonical,
        ok.raw_artifacts.cand_canonical
    );

    // Changed literal: mutate `21` -> `22` in the program body.
    let changed_prog = ref_prog.replacen("21", "22", 1);
    assert_ne!(changed_prog, ref_prog);
    let bad = fixture.matching_candidate(
        Some(changed_prog.as_bytes()),
        Some(ref_test.as_bytes()),
        &[],
        &[],
        &[],
    );
    let fail = compare_row(&fixture.as_input(), &bad, &formatter, DiffLimits::default());
    assert_eq!(fail.summary.verdict, RowVerdict::Mismatch);
    assert_eq!(
        fail.summary.failure_kind,
        Some(CompareFailureKind::CanonicalBytesDiffer)
    );
    let diff = fail
        .summary
        .diff
        .as_ref()
        .ok_or_else(|| "expected bounded diff".to_owned())?;
    assert_eq!(diff.first_diff.ref_byte, Some(b'1'));
    assert_eq!(diff.first_diff.cand_byte, Some(b'2'));
    assert!(diff.first_diff.line >= 1);
    assert!(diff.first_diff.column >= 1);
    assert!(diff.preview.contains('-') && diff.preview.contains('+'));
    assert_eq!(
        fail.raw_artifacts.cand_raw_program.as_deref(),
        Some(changed_prog.as_bytes())
    );
    assert!(fail.raw_artifacts.ref_canonical.is_some());
    assert!(fail.raw_artifacts.cand_canonical.is_some());

    Ok(())
}

#[test]
fn missing_comment_and_missing_section_fail_closed() -> Result<(), String> {
    let formatter = live_formatter()?;

    // Missing comment in test-only fixture.
    let test_only = build_fixture("corpus/reference/case/sections/test-only-file.fab")?;
    let ref_test = std::str::from_utf8(
        test_only
            .raw_test
            .as_deref()
            .ok_or_else(|| "missing raw test".to_owned())?,
    )
    .map_err(|err| err.to_string())?;
    let stripped_test: String = ref_test
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    assert_ne!(stripped_test, ref_test);
    let no_comment =
        test_only.matching_candidate(None, Some(stripped_test.as_bytes()), &[], &[], &[]);
    let comment_res = compare_row(
        &test_only.as_input(),
        &no_comment,
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(comment_res.summary.verdict, RowVerdict::Mismatch);
    assert_eq!(
        comment_res.summary.failure_kind,
        Some(CompareFailureKind::CanonicalBytesDiffer)
    );

    // Missing section raw bytes on mixed fixture.
    let mixed = build_fixture("corpus/reference/case/sections/program-and-tests.fab")?;
    let missing_test_bytes =
        mixed.matching_candidate(mixed.raw_program.as_deref(), None, &[], &[], &[]);
    let missing_res = compare_row(
        &mixed.as_input(),
        &missing_test_bytes,
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(missing_res.summary.verdict, RowVerdict::Mismatch);
    assert_eq!(
        missing_res.summary.failure_kind,
        Some(CompareFailureKind::InvalidRawBytes)
    );

    // Missing section declared in candidate identity metadata.
    let truncated_sections = vec!["toml".to_owned(), "faber".to_owned()];
    let mut bad_sections = mixed.matching_candidate(
        mixed.raw_program.as_deref(),
        mixed.raw_test.as_deref(),
        &[],
        &[],
        &[],
    );
    bad_sections.sections = Some(&truncated_sections);
    let sec_res = compare_row(
        &mixed.as_input(),
        &bad_sections,
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(sec_res.summary.verdict, RowVerdict::Mismatch);
    assert_eq!(
        sec_res.summary.failure_kind,
        Some(CompareFailureKind::IdentityMismatch)
    );

    Ok(())
}

#[test]
fn reject_comparison_uses_a4_identity_multiplicity_and_preserves_post_source() -> Result<(), String>
{
    let formatter = live_formatter()?;
    let reject =
        build_fixture("corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab")?;
    let base_diags = &reject.row.judged.source_diagnostics;
    assert!(!base_diags.is_empty());

    // Matching reject with shifted span/line and added volatile offset arg + warning.
    let mut shifted_diags = base_diags.clone();
    if let Some(first) = shifted_diags.first_mut() {
        first.span = Some(RecordedSpan {
            start: 999,
            end: 1005,
        });
        first.line = Some(77);
        first.args.push(RecordedDiagnosticArg {
            name: "binding_start".to_owned(),
            value: "123".to_owned(),
        });
    }
    shifted_diags.push(RecordedDiagnostic {
        severity: "warning".to_owned(),
        phase: "analysis".to_owned(),
        code: Some("W0001".to_owned()),
        diagnostic_id: None,
        issue: None,
        args: Vec::new(),
        span: None,
        line: Some(1),
    });
    let match_cand = reject.matching_candidate(None, None, &shifted_diags, &[], &[]);
    let ok = compare_row(
        &reject.as_input(),
        &match_cand,
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(
        ok.summary.verdict,
        RowVerdict::Match,
        "{:?}",
        ok.summary.reason
    );
    assert_eq!(ok.summary.diagnostics.candidate_warnings.len(), 1);
    assert!(
        ok.summary
            .diagnostics
            .reject_diff
            .as_ref()
            .is_some_and(|diff| diff.matches)
    );

    // Wrong phase.
    let mut wrong_phase = base_diags.clone();
    if let Some(first) = wrong_phase.first_mut() {
        first.phase = "lex".to_owned();
    }
    let res = compare_row(
        &reject.as_input(),
        &reject.matching_candidate(None, None, &wrong_phase, &[], &[]),
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(
        res.summary.failure_kind,
        Some(CompareFailureKind::RejectMismatch)
    );

    // Wrong code.
    let mut wrong_code = base_diags.clone();
    if let Some(first) = wrong_code.first_mut() {
        first.code = Some("E9999".to_owned());
    }
    let res = compare_row(
        &reject.as_input(),
        &reject.matching_candidate(None, None, &wrong_code, &[], &[]),
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(
        res.summary.failure_kind,
        Some(CompareFailureKind::RejectMismatch)
    );

    // Wrong multiplicity (duplicate same diagnostic).
    let mut dup_diags = base_diags.clone();
    dup_diags.extend(base_diags.clone());
    let res = compare_row(
        &reject.as_input(),
        &reject.matching_candidate(None, None, &dup_diags, &[], &[]),
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(
        res.summary.failure_kind,
        Some(CompareFailureKind::RejectMismatch)
    );
    let diff = res
        .summary
        .diagnostics
        .reject_diff
        .as_ref()
        .ok_or_else(|| "missing reject diff".to_owned())?;
    assert!(!diff.count_mismatches.is_empty());

    // Wrong stable arg.
    let mut wrong_arg = base_diags.clone();
    if let Some(first) = wrong_arg.first_mut() {
        first.args.push(RecordedDiagnosticArg {
            name: "expected".to_owned(),
            value: "different".to_owned(),
        });
    }
    let res = compare_row(
        &reject.as_input(),
        &reject.matching_candidate(None, None, &wrong_arg, &[], &[]),
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(
        res.summary.failure_kind,
        Some(CompareFailureKind::RejectMismatch)
    );

    // Post-source failure preserved alongside matching source reject diagnostics.
    let post_err = vec![RecordedDiagnostic {
        severity: "error".to_owned(),
        phase: "codegen".to_owned(),
        code: Some("E0049".to_owned()),
        diagnostic_id: None,
        issue: Some("emit_failed".to_owned()),
        args: Vec::new(),
        span: None,
        line: None,
    }];
    let res = compare_row(
        &reject.as_input(),
        &reject.matching_candidate(None, None, base_diags, &post_err, &[]),
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(
        res.summary.failure_kind,
        Some(CompareFailureKind::PostSourceFailure)
    );
    assert_eq!(
        res.summary.diagnostics.candidate_post_source_errors.len(),
        1
    );
    assert_eq!(
        res.summary
            .diagnostics
            .raw_candidate_post_source_diagnostics,
        post_err
    );

    Ok(())
}

#[test]
fn acceptance_flips_recovery_incomplete_generation_and_terminal_failures() -> Result<(), String> {
    let formatter = live_formatter()?;
    let mixed = build_fixture("corpus/reference/case/sections/program-and-tests.fab")?;
    let reject =
        build_fixture("corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab")?;

    // Baseline emitted, candidate rejected -> AcceptanceFlip.
    let mut flipped_reject = mixed.matching_candidate(None, None, &[], &[], &[]);
    flipped_reject.status = CandidateStatus::Rejected;
    flipped_reject.stage = ReferenceStage::SourceAnalysis;
    assert_eq!(
        compare_row(
            &mixed.as_input(),
            &flipped_reject,
            &formatter,
            DiffLimits::default()
        )
        .summary
        .failure_kind,
        Some(CompareFailureKind::AcceptanceFlip)
    );

    // Baseline reject, candidate emitted -> AcceptanceFlip.
    let mut flipped_accept = reject.matching_candidate(None, None, &[], &[], &[]);
    flipped_accept.status = CandidateStatus::Emitted;
    flipped_accept.stage = ReferenceStage::Complete;
    assert_eq!(
        compare_row(
            &reject.as_input(),
            &flipped_accept,
            &formatter,
            DiffLimits::default()
        )
        .summary
        .failure_kind,
        Some(CompareFailureKind::AcceptanceFlip)
    );

    // Recovery used -> RecoveryUsed.
    let mut recovered = mixed.matching_candidate(
        mixed.raw_program.as_deref(),
        mixed.raw_test.as_deref(),
        &[],
        &[],
        &[],
    );
    recovered.used_recovery = true;
    assert_eq!(
        compare_row(
            &mixed.as_input(),
            &recovered,
            &formatter,
            DiffLimits::default()
        )
        .summary
        .failure_kind,
        Some(CompareFailureKind::RecoveryUsed)
    );

    // Incomplete re-admission -> IncompleteGeneration.
    let mut no_readmit = mixed.matching_candidate(
        mixed.raw_program.as_deref(),
        mixed.raw_test.as_deref(),
        &[],
        &[],
        &[],
    );
    no_readmit.program_flags = Some(SectionEmitFlags {
        analysis_ran: true,
        generator_invoked: true,
        reanalysis_ran: true,
        reanalysis_passed: false,
    });
    assert_eq!(
        compare_row(
            &mixed.as_input(),
            &no_readmit,
            &formatter,
            DiffLimits::default()
        )
        .summary
        .failure_kind,
        Some(CompareFailureKind::IncompleteGeneration)
    );

    // Substituted generator -> IncompleteGeneration.
    let mut substituted = mixed.matching_candidate(
        mixed.raw_program.as_deref(),
        mixed.raw_test.as_deref(),
        &[],
        &[],
        &[],
    );
    substituted.generator_substituted = true;
    assert_eq!(
        compare_row(
            &mixed.as_input(),
            &substituted,
            &formatter,
            DiffLimits::default()
        )
        .summary
        .failure_kind,
        Some(CompareFailureKind::IncompleteGeneration)
    );

    // Crashes, refusals, unsupported, post-source, infrastructure errors.
    for (status, expected) in [
        (CandidateStatus::Crashed, CompareFailureKind::CandidateCrash),
        (
            CandidateStatus::Refused,
            CompareFailureKind::CandidateRefusal,
        ),
        (
            CandidateStatus::Unsupported,
            CompareFailureKind::UnsupportedResult,
        ),
        (
            CandidateStatus::PostSourceFailed,
            CompareFailureKind::PostSourceFailure,
        ),
        (
            CandidateStatus::InfrastructureError,
            CompareFailureKind::InfrastructureError,
        ),
    ] {
        let mut cand = mixed.matching_candidate(None, None, &[], &[], &[]);
        cand.status = status;
        cand.detail = Some("simulated");
        assert_eq!(
            compare_row(&mixed.as_input(), &cand, &formatter, DiffLimits::default())
                .summary
                .failure_kind,
            Some(expected)
        );
    }

    Ok(())
}

#[test]
fn stale_data_and_complete_set_integrity_checks() -> Result<(), String> {
    let formatter = live_formatter()?;
    let mixed = build_fixture("corpus/reference/case/sections/program-and-tests.fab")?;
    let test_only = build_fixture("corpus/reference/case/sections/test-only-file.fab")?;
    let reject =
        build_fixture("corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab")?;
    let fixtures = [&mixed, &test_only, &reject];
    let metadata = eligible_metadata_for(formatter.provenance(), &fixtures);

    let baselines = vec![mixed.as_input(), test_only.as_input(), reject.as_input()];
    let c_mixed = mixed.matching_candidate(
        mixed.raw_program.as_deref(),
        mixed.raw_test.as_deref(),
        &[],
        &[],
        &[],
    );
    let c_test = test_only.matching_candidate(None, test_only.raw_test.as_deref(), &[], &[], &[]);
    let c_reject =
        reject.matching_candidate(None, None, &reject.row.judged.source_diagnostics, &[], &[]);

    // Positive complete set.
    let pass = compare_case_set(
        &metadata,
        &baselines,
        &[c_mixed.clone(), c_test.clone(), c_reject.clone()],
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(pass.summary.verdict, RunVerdict::Pass);
    assert_eq!(pass.summary.matched_count, 3);
    assert_eq!(pass.summary.emitted_matched_count, 2);
    assert_eq!(pass.summary.reject_matched_count, 1);
    assert_eq!(pass.summary.failed_count, 0);
    assert!(pass.summary.set_errors.is_empty());
    let json = serde_json::to_string(&pass.summary).map_err(|err| err.to_string())?;
    let decoded: super::CompareSummary =
        serde_json::from_str(&json).map_err(|err| err.to_string())?;
    assert_eq!(decoded, pass.summary);

    // Missing candidate row.
    let missing = compare_case_set(
        &metadata,
        &baselines,
        &[c_mixed.clone(), c_reject.clone()],
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(missing.summary.verdict, RunVerdict::Fail);
    assert!(
        missing
            .summary
            .set_errors
            .iter()
            .any(|err| err.kind == CompareFailureKind::MissingCandidateRow)
    );

    // Extra candidate row.
    let mut extra_cand = c_mixed.clone();
    extra_cand.path = "corpus/reference/extra.fab";
    extra_cand.case_id = "extra.fab";
    let extra = compare_case_set(
        &metadata,
        &baselines,
        &[
            c_mixed.clone(),
            c_test.clone(),
            c_reject.clone(),
            extra_cand,
        ],
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(extra.summary.verdict, RunVerdict::Fail);
    assert!(
        extra
            .summary
            .set_errors
            .iter()
            .any(|err| err.kind == CompareFailureKind::ExtraCandidateRow)
    );

    // Duplicate candidate row.
    let dup = compare_case_set(
        &metadata,
        &baselines,
        &[
            c_mixed.clone(),
            c_mixed.clone(),
            c_test.clone(),
            c_reject.clone(),
        ],
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(dup.summary.verdict, RunVerdict::Fail);
    assert!(
        dup.summary
            .set_errors
            .iter()
            .any(|err| err.kind == CompareFailureKind::DuplicateRow)
    );

    // Stale candidate input_sha256 and stale baseline_manifest_sha256.
    let mut stale_input = c_mixed.clone();
    let stale_hash = "0".repeat(64);
    stale_input.input_sha256 = &stale_hash;
    assert_eq!(
        compare_row(
            &mixed.as_input(),
            &stale_input,
            &formatter,
            DiffLimits::default()
        )
        .summary
        .failure_kind,
        Some(CompareFailureKind::StaleData)
    );

    let mut stale_pin = c_mixed;
    let stale_manifest = "f".repeat(64);
    stale_pin.baseline_manifest_sha256 = Some(&stale_manifest);
    let stale_set = compare_case_set(
        &metadata,
        &baselines,
        &[stale_pin, c_test, c_reject],
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(stale_set.summary.verdict, RunVerdict::Fail);
    assert!(
        stale_set
            .summary
            .rows
            .iter()
            .any(|row| row.failure_kind == Some(CompareFailureKind::StaleData))
    );

    Ok(())
}

#[test]
fn frozen_formatter_and_baseline_blocked_checks() -> Result<(), String> {
    let a6 = published_a6_metadata();

    // Missing raw-document canonicalizer entry on published A6 artifact -> BaselineBlocked.
    let unavailable = UnavailablePinnedFormatter::for_metadata(
        &a6,
        "published b1b97ed8c CLI predates direct raw-document canonicalize subcommand".to_owned(),
    );
    let blocked = compare_case_set(&a6, &[], &[], &unavailable, DiffLimits::default());
    assert_eq!(blocked.summary.verdict, RunVerdict::BaselineBlocked);
    assert_eq!(blocked.summary.matched_count, 0);
    assert_eq!(blocked.summary.failed_count, 0);
    assert!(matches!(
        blocked.summary.baseline_blocked,
        Some(BaselineBlockedReason::MissingFormatterCapability {
            ref missing_capability,
            ref pinned_git_revision,
            ref pinned_runner_sha256,
            ..
        }) if missing_capability == REQUIRED_RAW_CANONICALIZER_CAPABILITY
            && pinned_git_revision == PINNED_A6_GIT_REVISION
            && pinned_runner_sha256 == PINNED_A6_RUNNER_BINARY_SHA256
    ));

    // Fresh build from main (different runner/formatter digest) cannot stand in.
    let live = live_formatter()?;
    assert!(matches!(
        verify_baseline_and_formatter(&a6, live.provenance()),
        Err(BaselineBlockedReason::RunnerIdentityMismatch { .. })
    ));

    // Narrowed features (hir-faber only) cannot stand in for A6 default features.
    let mut narrowed_prov = FormatterProvenance {
        runner_binary_sha256: a6.runner_binary_sha256.clone(),
        formatter_binary_sha256: a6.formatter_binary_sha256.clone(),
        cargo_features: vec!["hir-faber".to_owned()],
        options: a6.options.clone(),
        bootstrap_pin_sha256: a6.bootstrap_pin_sha256.clone(),
        locale_content_sha256: a6.locale_content_sha256.clone(),
        library_content_sha256: a6.library_content_sha256.clone(),
        provider: FormatterProviderKind::InProcessA3CanonicalizeDocument,
    };
    assert!(matches!(
        verify_baseline_and_formatter(&a6, &narrowed_prov),
        Err(BaselineBlockedReason::CargoFeaturesMismatch { .. })
    ));

    // Unproven external entry (extra HIR emission or original-source fallback) is blocked.
    narrowed_prov.cargo_features = a6.cargo_features.clone();
    narrowed_prov.provider = FormatterProviderKind::PinnedExternalRawEntry {
        entry: "faber format".to_owned(),
        binary_sha256: a6.formatter_binary_sha256.clone(),
        accepts_reconstructed_raw_document: true,
        avoids_extra_hir_emission: false,
        avoids_original_source_shortcut: true,
    };
    assert!(matches!(
        verify_baseline_and_formatter(&a6, &narrowed_prov),
        Err(BaselineBlockedReason::UnprovenExternalFormatter { .. })
    ));

    // Proven external entry with exact A6 identity passes.
    narrowed_prov.provider = FormatterProviderKind::PinnedExternalRawEntry {
        entry: "pinned-canonicalize-raw".to_owned(),
        binary_sha256: a6.formatter_binary_sha256.clone(),
        accepts_reconstructed_raw_document: true,
        avoids_extra_hir_emission: true,
        avoids_original_source_shortcut: true,
    };
    assert_eq!(verify_baseline_and_formatter(&a6, &narrowed_prov), Ok(()));

    // Ineligible snapshot blocked before provider check.
    let mut red = a6.clone();
    red.eligibility = BaselineEligibility::DiagnosticOnlyRed;
    red.eligibility_blockers = vec!["1 unexpected_reject case(s)".to_owned()];
    assert!(matches!(
        verify_baseline_and_formatter(&red, &narrowed_prov),
        Err(BaselineBlockedReason::SnapshotIneligible { .. })
    ));

    // Verify in-process formatter reports IN_PROCESS_FORMATTER_MODE.
    assert_eq!(
        live.provenance().options.formatter_mode,
        IN_PROCESS_FORMATTER_MODE
    );

    Ok(())
}

#[test]
fn compute_first_diff_handles_exact_offsets_eof_and_truncation() -> Result<(), String> {
    assert!(compute_first_diff(b"same\n", b"same\n", DiffLimits::default()).is_none());

    let diff = compute_first_diff(
        b"line1\nalpha\nline3\n",
        b"line1\nalpXa\nline3\n",
        DiffLimits::default(),
    )
    .ok_or_else(|| "expected diff".to_owned())?;
    assert_eq!(diff.first_diff.byte_offset, 9);
    assert_eq!(diff.first_diff.line, 2);
    assert_eq!(diff.first_diff.column, 4);
    assert_eq!(diff.first_diff.ref_byte, Some(b'h'));
    assert_eq!(diff.first_diff.cand_byte, Some(b'X'));
    assert!(!diff.truncated);

    let eof_diff = compute_first_diff(b"abc", b"abcd", DiffLimits::default())
        .ok_or_else(|| "expected eof diff".to_owned())?;
    assert_eq!(eof_diff.first_diff.byte_offset, 3);
    assert_eq!(eof_diff.first_diff.ref_byte, None);
    assert_eq!(eof_diff.first_diff.cand_byte, Some(b'd'));

    let bounded = compute_first_diff(
        b"a\nb\nc\nd\ne\nf\n",
        b"a\nb\nX\nd\ne\nf\n",
        DiffLimits {
            max_bytes: 20,
            max_lines: 2,
            context_lines: 2,
        },
    )
    .ok_or_else(|| "expected bounded diff".to_owned())?;
    assert!(bounded.truncated);
    assert!(bounded.preview.len() <= 20);

    Ok(())
}

#[test]
fn build_bounded_preview_shows_line_ending_and_trailing_newline_diffs() -> Result<(), String> {
    let crlf_diff = compute_first_diff(b"alpha\n", b"alpha\r\n", DiffLimits::default())
        .ok_or_else(|| "expected crlf diff".to_owned())?;
    assert!(
        crlf_diff.preview.contains("-1| alpha\\n"),
        "{}",
        crlf_diff.preview
    );
    assert!(
        crlf_diff.preview.contains("+1| alpha\\r\\n"),
        "{}",
        crlf_diff.preview
    );

    let trailing_diff = compute_first_diff(b"alpha\n", b"alpha\n\n", DiffLimits::default())
        .ok_or_else(|| "expected trailing newline diff".to_owned())?;
    assert!(
        trailing_diff.preview.contains("+2| \\n"),
        "{}",
        trailing_diff.preview
    );

    let missing_nl = compute_first_diff(b"alpha", b"alpha\n", DiffLimits::default())
        .ok_or_else(|| "expected missing newline diff".to_owned())?;
    assert!(
        missing_nl.preview.contains("-1| alpha"),
        "{}",
        missing_nl.preview
    );
    assert!(
        missing_nl.preview.contains("+1| alpha\\n"),
        "{}",
        missing_nl.preview
    );
    Ok(())
}

#[test]
fn emitted_candidate_with_source_error_never_matches_and_warnings_dedupe() -> Result<(), String> {
    let fixture = build_fixture("corpus/reference/case/sections/program-and-tests.fab")?;
    let formatter = live_formatter()?;
    let source_err = RecordedDiagnostic {
        phase: "semantic".to_owned(),
        code: Some("E0999".to_owned()),
        diagnostic_id: None,
        severity: "error".to_owned(),
        issue: Some("injected_source_error".to_owned()),
        span: None,
        line: Some(1),
        args: Vec::new(),
    };
    let cand = fixture.matching_candidate(
        fixture.raw_program.as_deref(),
        fixture.raw_test.as_deref(),
        std::slice::from_ref(&source_err),
        &[],
        &[],
    );
    let cmp = compare_row(
        &fixture.as_input(),
        &cand,
        &formatter,
        DiffLimits::default(),
    );
    assert_eq!(cmp.summary.verdict, RowVerdict::Mismatch);
    assert_eq!(
        cmp.summary.failure_kind,
        Some(CompareFailureKind::IncompleteGeneration)
    );

    let mut target = vec![source_err.clone()];
    super::extend_unique_diagnostics(&mut target, [source_err.clone(), source_err]);
    assert_eq!(target.len(), 1);
    Ok(())
}

#[cfg(unix)]
#[test]
fn hash_directory_tree_rejects_escape_and_terminates_on_cycle() -> Result<(), String> {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let root = temp.path().join("root");
    let outside = temp.path().join("outside.txt");
    fs::create_dir_all(root.join("sub")).map_err(|error| error.to_string())?;
    fs::write(&outside, b"secret").map_err(|error| error.to_string())?;
    fs::write(root.join("a.txt"), b"ok").map_err(|error| error.to_string())?;
    symlink(root.join("a.txt"), root.join("b.txt")).map_err(|error| error.to_string())?;
    symlink(&root, root.join("sub/loop")).map_err(|error| error.to_string())?;

    let sha = super::hash_directory_tree(&root)?;
    assert_eq!(sha.len(), 64);

    symlink(&outside, root.join("escape.txt")).map_err(|error| error.to_string())?;
    assert!(
        super::hash_directory_tree(&root).is_err_and(|msg| msg.contains("symlink escapes root"))
    );
    Ok(())
}
