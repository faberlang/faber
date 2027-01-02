//! Internal data-invariant and real-corpus tests for `native_roundtrip::coverage`.
//!
//! Uses only real `corpus/reference` fixture files for compiler observation and non-Faber
//! synthetic JSONL snapshot rows for reconciliation, blocker, determinism, and owner-mapping
//! invariants. No Faber source programs are embedded in Rust.

use super::{
    A6_CASE_COUNT, A6_GIT_REVISION, A6_SUITE, COVERAGE_INDEX_FILE, COVERAGE_ROWS_FILE,
    COVERAGE_SCHEMA_VERSION, COVERAGE_SMOKE_FILE, COVERAGE_SUMMARY_FILE, CoverageBlockerKind,
    CoverageOptions, CoverageRow, CoverageStatus, TraceStatus, coverage, map_owners_for_row,
    observe_source_bytes, run_coverage_with_options, select_smoke_families, source_inventory_index,
    write_coverage_outputs,
};
use crate::native_roundtrip::inventory::{
    INVENTORY_SCHEMA_VERSION, InventoryEntry, ReconciliationReport,
};
use crate::native_roundtrip::normalize::{BlobRef, SectionEmitFlags};
use crate::native_roundtrip::outcome::{
    NormalizationOutcomeInput, NormalizationStatus, OutcomeKind, judge_case_outcome,
};
use crate::native_roundtrip::reference::{
    REFERENCE_SCHEMA_VERSION, RecordedDiagnostic, ReferenceEntry, ReferenceStage, ReferenceStatus,
};
use crate::native_roundtrip::snapshot::{
    BaselineEligibility, BaselineResultRow, IN_PROCESS_FORMATTER_MODE, MANIFEST_FILE, RESULTS_FILE,
    SNAPSHOT_FILE, SNAPSHOT_SCHEMA_VERSION, SnapshotMetadata, SnapshotOptions, SnapshotPlatform,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn synthetic_blob(dir: &Path, payload: &[u8]) -> BlobRef {
    let sha = handroll::sha256_hex(payload);
    let prefix = &sha[..2];
    let rel = format!("blobs/sha256/{prefix}/{sha}.fab");
    let full = dir.join(&rel);
    if let Some(parent) = full.parent() {
        let created = fs::create_dir_all(parent);
        assert!(created.is_ok());
    }
    let written = fs::write(&full, payload);
    assert!(written.is_ok());
    BlobRef {
        sha256: sha,
        bytes: payload.len(),
        blob: rel,
    }
}

fn synthetic_inv_and_row(
    dir: &Path,
    path: &str,
    case_id: &str,
    locale: &str,
    outcome: OutcomeKind,
    input_sha: &str,
) -> (InventoryEntry, BaselineResultRow) {
    let inv = InventoryEntry {
        schema: INVENTORY_SCHEMA_VERSION,
        path: path.to_owned(),
        case_id: case_id.to_owned(),
        input_sha256: input_sha.to_owned(),
        locale: locale.to_owned(),
        sections: vec!["toml".to_owned(), "faber".to_owned()],
        has_program: true,
        has_test_section: false,
        test_only: false,
        declared_diagnostic: if outcome == OutcomeKind::ExpectedReject {
            Some("E0396".to_owned())
        } else {
            None
        },
        declared_diagnostics: Vec::new(),
        reject_tokens: if outcome == OutcomeKind::ExpectedReject {
            vec!["E0396".to_owned()]
        } else {
            Vec::new()
        },
        bound_target: None,
        target_overrides: BTreeMap::new(),
        category: None,
        domain: None,
        check_only: false,
        no_expected: None,
    };

    let (
        reference_status,
        reference_stage,
        program_flags,
        raw_program,
        reconstructed,
        canonical,
        source_diagnostics,
        norm_input,
    ) = if outcome == OutcomeKind::Emitted {
        let blob = synthetic_blob(dir, b"placeholder\n");
        let flags = SectionEmitFlags {
            analysis_ran: true,
            generator_invoked: true,
            reanalysis_ran: true,
            reanalysis_passed: true,
        };
        (
            ReferenceStatus::Emitted,
            ReferenceStage::Complete,
            Some(flags),
            Some(blob.clone()),
            Some(blob.clone()),
            Some(blob),
            Vec::new(),
            Some(NormalizationOutcomeInput {
                status: NormalizationStatus::Succeeded,
                stage: "canonical".to_owned(),
                reason: None,
                diagnostics: Vec::new(),
            }),
        )
    } else {
        (
            ReferenceStatus::Failed,
            ReferenceStage::SourceAnalysis,
            None,
            None,
            None,
            None,
            vec![RecordedDiagnostic {
                severity: "error".to_owned(),
                phase: "parse".to_owned(),
                code: Some("E0396".to_owned()),
                diagnostic_id: None,
                issue: None,
                args: Vec::new(),
                span: None,
                line: None,
            }],
            None,
        )
    };

    let ref_flags = program_flags.unwrap_or(SectionEmitFlags::NONE);
    let ref_entry = ReferenceEntry {
        schema: REFERENCE_SCHEMA_VERSION,
        path: inv.path.clone(),
        case_id: inv.case_id.clone(),
        input_sha256: inv.input_sha256.clone(),
        locale: inv.locale.clone(),
        has_program: inv.has_program,
        has_test_section: inv.has_test_section,
        test_only: inv.test_only,
        status: reference_status,
        stage: reference_stage,
        analysis_ran: ref_flags.analysis_ran,
        generator_invoked: ref_flags.generator_invoked,
        generator_substituted: false,
        reanalysis_ran: ref_flags.reanalysis_ran,
        reanalysis_passed: ref_flags.reanalysis_passed,
        source_body_sha256: None,
        raw_program_sha256: raw_program.as_ref().map(|blob| blob.sha256.clone()),
        raw_program_bytes: raw_program.as_ref().map(|blob| blob.bytes),
        raw_program_blob: raw_program.as_ref().map(|blob| blob.blob.clone()),
        body_changed_from_source: None,
        source_diagnostics,
        post_source_diagnostics: Vec::new(),
        reanalysis_diagnostics: Vec::new(),
    };
    let judged = judge_case_outcome(&inv, &ref_entry, norm_input.as_ref());
    assert_eq!(judged.outcome, outcome);

    let row = BaselineResultRow {
        schema: SNAPSHOT_SCHEMA_VERSION,
        path: path.to_owned(),
        case_id: case_id.to_owned(),
        input_sha256: input_sha.to_owned(),
        locale: locale.to_owned(),
        has_program: true,
        has_test_section: false,
        test_only: false,
        program_flags,
        test_flags: None,
        raw_program,
        raw_test: None,
        reconstructed,
        canonical,
        canonical_program_reemitted: outcome == OutcomeKind::Emitted,
        canonical_test_reemitted: false,
        section_warnings: Vec::new(),
        unknown_sections: Vec::new(),
        judged,
    };
    (inv, row)
}

fn write_synthetic_snapshot(
    dir: &Path,
    suite: &str,
    git_revision: &str,
    git_dirty: bool,
    case_filter: Option<&str>,
    eligibility: BaselineEligibility,
    items: Vec<(InventoryEntry, BaselineResultRow)>,
) {
    let mut manifest_text = String::new();
    let mut results_text = String::new();
    let mut counts_by_outcome = BTreeMap::new();
    let mut counts_by_locale = BTreeMap::new();
    let mut counts_by_stage = BTreeMap::new();
    let mut digest_lines = Vec::new();

    for (inv, row) in &items {
        let m_line = serde_json::to_string(inv);
        let r_line = serde_json::to_string(row);
        assert!(m_line.is_ok() && r_line.is_ok());
        manifest_text.push_str(m_line.as_deref().unwrap_or(""));
        manifest_text.push('\n');
        results_text.push_str(r_line.as_deref().unwrap_or(""));
        results_text.push('\n');

        *counts_by_outcome
            .entry(row.judged.outcome.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_locale.entry(inv.locale.clone()).or_insert(0) += 1;
        *counts_by_stage
            .entry(row.judged.reference_stage.as_str().to_owned())
            .or_insert(0) += 1;
        let canon = row
            .canonical
            .as_ref()
            .map_or("none", |blob| blob.sha256.as_str());
        digest_lines.push(format!(
            "{}\0{}\0{canon}\n",
            row.path,
            row.judged.outcome.as_str()
        ));
    }

    let manifest_sha256 = handroll::sha256_hex(manifest_text.as_bytes());
    let results_sha256 = handroll::sha256_hex(results_text.as_bytes());
    let canonical_corpus_sha256 = handroll::sha256_hex(digest_lines.concat().as_bytes());

    let mut eligibility_blockers = Vec::new();
    if git_dirty {
        eligibility_blockers.push("dirty working tree".to_owned());
    }
    if case_filter.is_some() {
        eligibility_blockers.push("partial --case filter".to_owned());
    }
    if eligibility != BaselineEligibility::EligibleGreen && eligibility_blockers.is_empty() {
        eligibility_blockers.push("synthetic_blocker".to_owned());
    }

    let metadata = SnapshotMetadata {
        schema: SNAPSHOT_SCHEMA_VERSION,
        complete: true,
        git_revision: git_revision.to_owned(),
        git_dirty,
        suite: suite.to_owned(),
        suite_revision: "0".repeat(40),
        case_filter: case_filter.map(str::to_owned),
        runner_binary_sha256: "1".repeat(64),
        formatter_binary_sha256: "1".repeat(64),
        cargo_features: vec!["hir-faber".to_owned()],
        bootstrap_pin_sha256: "2".repeat(64),
        bootstrap_pin_version: Some("1.42.0".to_owned()),
        toolchain: "rustc test".to_owned(),
        platform: SnapshotPlatform {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
        },
        locale_content_sha256: "3".repeat(64),
        library_home: "native".to_owned(),
        library_content_sha256: "4".repeat(64),
        options: SnapshotOptions {
            route: "faber".to_owned(),
            canonical_style: "canonical".to_owned(),
            width: None,
            translate: false,
            formatter_mode: IN_PROCESS_FORMATTER_MODE.to_owned(),
        },
        manifest_sha256,
        results_sha256,
        canonical_corpus_sha256,
        reconciliation: ReconciliationReport {
            schema: INVENTORY_SCHEMA_VERSION,
            suite: suite.to_owned(),
            case_filter: case_filter.map(str::to_owned),
            filesystem_fab_count: items.len(),
            discovered_case_count: items.len(),
            inventoried_count: items.len(),
            counts_by_locale: counts_by_locale.clone(),
            with_test_section_count: 0,
            test_only_count: 0,
            discrepancies: Vec::new(),
        },
        counts_by_outcome,
        counts_by_locale,
        counts_by_stage,
        eligibility,
        eligibility_blockers,
    };

    assert!(fs::write(dir.join(MANIFEST_FILE), manifest_text).is_ok());
    assert!(fs::write(dir.join(RESULTS_FILE), results_text).is_ok());
    let encoded = serde_json::to_string_pretty(&metadata);
    assert!(encoded.is_ok());
    assert!(fs::write(dir.join(SNAPSHOT_FILE), encoded.unwrap_or_default()).is_ok());
}

#[test]
fn source_inventory_index_covers_all_six_docs_and_nineteen_crates() {
    let root = repo_root();
    let index = source_inventory_index(Some(&root));
    assert_eq!(index.len(), 6);

    let issues: Vec<&str> = index.iter().map(|entry| entry.issue.as_str()).collect();
    assert_eq!(
        issues,
        vec!["#5264", "#5265", "#5266", "#5267", "#5268", "#5269"]
    );

    let mut crates = BTreeSet::new();
    for entry in &index {
        assert!(
            entry
                .doc_path
                .starts_with("docs/verification/native-roundtrip/")
        );
        assert!(!entry.owner_leaves.is_empty());
        assert!(!entry.rust_crates.is_empty());
        for crate_path in &entry.rust_crates {
            assert!(
                root.join(crate_path).is_dir(),
                "expected crate path to exist: {crate_path}"
            );
            crates.insert(crate_path.as_str());
        }
    }
    assert_eq!(crates.len(), 19);
}

#[test]
fn coverage_blocks_on_dirty_filtered_wrong_revision_non_reference_and_mixed_suite() {
    let tmp = tempfile::tempdir();
    assert!(tmp.is_ok());
    let Ok(tmp) = tmp else { return };
    let base = tmp.path();

    let sha = handroll::sha256_hex(b"placeholder-input");
    let items = vec![
        synthetic_inv_and_row(
            base,
            "corpus/behavior/sample/main.fab",
            "behavior/sample/main.fab",
            "en",
            OutcomeKind::Emitted,
            &sha,
        ),
        synthetic_inv_and_row(
            base,
            "corpus/reference/alpha/a.fab",
            "alpha/a.fab",
            "la",
            OutcomeKind::ExpectedReject,
            &sha,
        ),
    ];
    write_synthetic_snapshot(
        base,
        "corpus/behavior",
        &"a".repeat(40),
        true,
        Some("alpha/a.fab"),
        BaselineEligibility::DiagnosticOnlyRed,
        items,
    );

    let output = run_coverage_with_options(&CoverageOptions {
        baseline_dir: base.to_path_buf(),
        observe_source_root: None,
        library_home: None,
        require_observed_traces: true,
        require_a6_revision: true,
        require_inventory_docs: false,
    });
    assert!(output.is_ok(), "unexpected error: {output:?}");
    let Ok(output) = output else { return };
    assert_eq!(output.summary.status, CoverageStatus::Blocked);
    assert_eq!(output.summary.expected_denominator, A6_CASE_COUNT);
    assert_eq!(output.summary.reconciled_once_count, 2);

    let kinds: BTreeSet<CoverageBlockerKind> =
        output.summary.blockers.iter().map(|b| b.kind).collect();
    assert!(kinds.contains(&CoverageBlockerKind::NonReferenceSuite));
    assert!(kinds.contains(&CoverageBlockerKind::DirtyBaseline));
    assert!(kinds.contains(&CoverageBlockerKind::FilteredBaseline));
    assert!(kinds.contains(&CoverageBlockerKind::RevisionMismatch));
    assert!(kinds.contains(&CoverageBlockerKind::BaselineFault));
    assert!(kinds.contains(&CoverageBlockerKind::DenominatorMismatch));
    assert!(kinds.contains(&CoverageBlockerKind::MixedSuiteCase));
    assert!(kinds.contains(&CoverageBlockerKind::IncompleteEvidence));
}

#[test]
fn coverage_blocks_on_missing_or_corrupt_snapshot() {
    let tmp = tempfile::tempdir();
    assert!(tmp.is_ok());
    let Ok(tmp) = tmp else { return };

    let missing_dir = tmp.path().join("does-not-exist");
    assert!(coverage(&missing_dir, &tmp.path().join("out")).is_err());

    let corrupt_dir = tmp.path().join("corrupt");
    assert!(fs::create_dir_all(&corrupt_dir).is_ok());
    assert!(fs::write(corrupt_dir.join(SNAPSHOT_FILE), b"{not-json").is_ok());
    assert!(coverage(&corrupt_dir, &tmp.path().join("out2")).is_err());
}

#[test]
fn coverage_blocks_on_identity_mismatch_for_pinned_input() {
    let tmp = tempfile::tempdir();
    assert!(tmp.is_ok());
    let Ok(tmp) = tmp else { return };
    let base = tmp.path().join("baseline");
    let root = tmp.path().join("repo");
    assert!(fs::create_dir_all(&base).is_ok());
    let file_rel = "corpus/reference/sample/case.fab";
    let full = root.join(file_rel);
    if let Some(parent) = full.parent() {
        assert!(fs::create_dir_all(parent).is_ok());
    }
    assert!(fs::write(&full, b"drifted-bytes").is_ok());

    let expected_sha = handroll::sha256_hex(b"pinned-bytes");
    let items = vec![synthetic_inv_and_row(
        &base,
        file_rel,
        "sample/case.fab",
        "en",
        OutcomeKind::Emitted,
        &expected_sha,
    )];
    write_synthetic_snapshot(
        &base,
        A6_SUITE,
        A6_GIT_REVISION,
        false,
        None,
        BaselineEligibility::EligibleGreen,
        items,
    );

    let output = run_coverage_with_options(&CoverageOptions {
        baseline_dir: base,
        observe_source_root: Some(root),
        library_home: None,
        require_observed_traces: true,
        require_a6_revision: true,
        require_inventory_docs: false,
    });
    assert!(output.is_ok(), "unexpected error: {output:?}");
    let Ok(output) = output else { return };
    assert_eq!(output.summary.status, CoverageStatus::Blocked);
    assert_eq!(output.rows.len(), 1);
    assert_eq!(output.rows[0].trace_status, TraceStatus::IdentityMismatch);
    assert!(
        output
            .summary
            .blockers
            .iter()
            .any(|b| b.kind == CoverageBlockerKind::IdentityMismatch)
    );
}

#[test]
fn smoke_selection_is_deterministic_and_reports_missing_sides() {
    let make_row = |case_id: &str, outcome: OutcomeKind, syntax: &[&str]| CoverageRow {
        schema: COVERAGE_SCHEMA_VERSION,
        path: format!("corpus/reference/{case_id}"),
        case_id: case_id.to_owned(),
        input_sha256: "0".repeat(64),
        locale: "en".to_owned(),
        sections: vec!["toml".to_owned(), "faber".to_owned()],
        has_program: true,
        has_test_section: false,
        test_only: false,
        bound_target: None,
        faber_target_accepts: false,
        outcome,
        reference_stage: if outcome == OutcomeKind::Emitted {
            ReferenceStage::Complete
        } else {
            ReferenceStage::SourceAnalysis
        },
        normalization_status: None,
        expected_reject_tokens: Vec::new(),
        diagnostic_codes: Vec::new(),
        diagnostic_ids: Vec::new(),
        diagnostic_phases: Vec::new(),
        warning_codes: Vec::new(),
        trace_status: TraceStatus::Observed,
        trace_detail: None,
        syntax_families: syntax.iter().map(|s| (*s).to_owned()).collect(),
        hir_families: Vec::new(),
        imports: Vec::new(),
        semantic_checks: Vec::new(),
        program_generator_invoked: outcome == OutcomeKind::Emitted,
        canonical_program_reemitted: outcome == OutcomeKind::Emitted,
        canonical_test_reemitted: false,
        owner_leaves: vec!["#5018".to_owned()],
    };

    let rows_a = vec![
        make_row("z/pos.fab", OutcomeKind::Emitted, &["syntax:stmt_func"]),
        make_row("a/pos.fab", OutcomeKind::Emitted, &["syntax:stmt_func"]),
        make_row(
            "m/neg.fab",
            OutcomeKind::ExpectedReject,
            &["syntax:stmt_func"],
        ),
        make_row(
            "p/only-pos.fab",
            OutcomeKind::Emitted,
            &["syntax:expr_call"],
        ),
    ];
    let mut rows_b = rows_a.clone();
    rows_b.reverse();

    let sel_a = select_smoke_families(&rows_a);
    let sel_b = select_smoke_families(&rows_b);
    assert_eq!(sel_a, sel_b);

    let func = sel_a.iter().find(|s| s.family == "syntax:stmt_func");
    assert!(func.is_some());
    if let Some(func) = func {
        assert_eq!(func.positive_case_id.as_deref(), Some("a/pos.fab"));
        assert_eq!(func.negative_case_id.as_deref(), Some("m/neg.fab"));
        assert!(func.positive_missing_reason.is_none());
        assert!(func.negative_missing_reason.is_none());
        assert!(!func.owner_leaves.is_empty());
    }

    let call = sel_a.iter().find(|s| s.family == "syntax:expr_call");
    assert!(call.is_some());
    if let Some(call) = call {
        assert_eq!(call.positive_case_id.as_deref(), Some("p/only-pos.fab"));
        assert!(call.negative_case_id.is_none());
        assert!(call.negative_missing_reason.is_some());
    }
}

#[test]
fn owner_mapping_ignores_filename_hints_and_uses_observed_data() {
    let mut row = CoverageRow {
        schema: COVERAGE_SCHEMA_VERSION,
        path: "corpus/reference/tensor/kernel/gpu/fake-name.fab".to_owned(),
        case_id: "tensor/kernel/gpu/fake-name.fab".to_owned(),
        input_sha256: "0".repeat(64),
        locale: "en".to_owned(),
        sections: vec!["faber".to_owned()],
        has_program: true,
        has_test_section: false,
        test_only: false,
        bound_target: None,
        faber_target_accepts: false,
        outcome: OutcomeKind::Emitted,
        reference_stage: ReferenceStage::Complete,
        normalization_status: None,
        expected_reject_tokens: Vec::new(),
        diagnostic_codes: Vec::new(),
        diagnostic_ids: Vec::new(),
        diagnostic_phases: Vec::new(),
        warning_codes: Vec::new(),
        trace_status: TraceStatus::Observed,
        trace_detail: None,
        syntax_families: Vec::new(),
        hir_families: Vec::new(),
        imports: Vec::new(),
        semantic_checks: Vec::new(),
        program_generator_invoked: false,
        canonical_program_reemitted: false,
        canonical_test_reemitted: false,
        owner_leaves: Vec::new(),
    };

    let owners_without_tensor_evidence = map_owners_for_row(&row);
    assert!(!owners_without_tensor_evidence.is_empty());
    assert!(!owners_without_tensor_evidence.iter().any(|l| l == "#5033"));
    assert!(!owners_without_tensor_evidence.iter().any(|l| l == "#5036"));

    row.semantic_checks
        .push("semantic:kernel_requirements".to_owned());
    let owners_with_kernel_evidence = map_owners_for_row(&row);
    assert!(owners_with_kernel_evidence.iter().any(|l| l == "#5036"));
}

#[test]
fn observe_real_corpus_reference_fixtures_and_reject_sha_mismatch() {
    let root = repo_root();
    let lib_home = root.join("native");

    let cases = [
        ("annotation/cli/cli.fab", "en", true),
        ("annotation/cape/receptio-air.fab", "la", true),
        (
            "reject/importa/import-unknown-norma-module-reject.fab",
            "la",
            false,
        ),
    ];

    for (case_id, locale, expect_hir) in cases {
        let full_path = root.join("corpus/reference").join(case_id);
        let bytes = fs::read(&full_path);
        assert!(
            bytes.is_ok(),
            "missing real fixture {}",
            full_path.display()
        );
        let Ok(bytes) = bytes else { continue };
        let sha = handroll::sha256_hex(&bytes);

        let wrong_sha = "f".repeat(64);
        assert!(
            observe_source_bytes(case_id, locale, &bytes, &wrong_sha, None, None).is_err(),
            "SHA-256 mismatch must fail closed for {case_id}"
        );

        let trace = observe_source_bytes(
            case_id,
            locale,
            &bytes,
            &sha,
            Some(&full_path),
            Some(&lib_home),
        );
        assert!(trace.is_ok(), "trace failed for {case_id}: {trace:?}");
        let Ok(trace) = trace else { continue };
        assert_eq!(trace.status, TraceStatus::Observed);
        assert!(
            !trace.syntax_families.is_empty(),
            "expected real AST families for {case_id}"
        );
        if expect_hir {
            assert!(
                trace.hir_available,
                "expected analyzed HIR for positive fixture {case_id}"
            );
            assert!(
                !trace.hir_families.is_empty(),
                "expected HIR families for positive fixture {case_id}"
            );
        } else {
            assert!(
                !trace.imports.is_empty(),
                "expected real import declaration observation for {case_id}"
            );
            assert!(
                !trace.observed_diagnostics.is_empty(),
                "expected real diagnostic observation for reject fixture {case_id}"
            );
        }
    }
}

#[test]
fn write_coverage_outputs_is_deterministic_across_repeated_writes() {
    let tmp = tempfile::tempdir();
    assert!(tmp.is_ok());
    let Ok(tmp) = tmp else { return };
    let base = tmp.path().join("baseline");
    assert!(fs::create_dir_all(&base).is_ok());

    let sha = handroll::sha256_hex(b"placeholder-input");
    let items = vec![
        synthetic_inv_and_row(
            &base,
            "corpus/reference/alpha/a.fab",
            "alpha/a.fab",
            "en",
            OutcomeKind::Emitted,
            &sha,
        ),
        synthetic_inv_and_row(
            &base,
            "corpus/reference/beta/b.fab",
            "beta/b.fab",
            "la",
            OutcomeKind::ExpectedReject,
            &sha,
        ),
    ];
    write_synthetic_snapshot(
        &base,
        A6_SUITE,
        A6_GIT_REVISION,
        false,
        None,
        BaselineEligibility::EligibleGreen,
        items,
    );

    let output = run_coverage_with_options(&CoverageOptions {
        baseline_dir: base,
        observe_source_root: None,
        library_home: None,
        require_observed_traces: false,
        require_a6_revision: true,
        require_inventory_docs: false,
    });
    assert!(output.is_ok(), "unexpected error: {output:?}");
    let Ok(output) = output else { return };

    let out_a = tmp.path().join("out-a");
    let out_b = tmp.path().join("out-b");
    assert!(write_coverage_outputs(&out_a, &output).is_ok());
    assert!(write_coverage_outputs(&out_b, &output).is_ok());

    for filename in [
        COVERAGE_ROWS_FILE,
        COVERAGE_SUMMARY_FILE,
        COVERAGE_SMOKE_FILE,
        COVERAGE_INDEX_FILE,
    ] {
        let a = fs::read(out_a.join(filename));
        let b = fs::read(out_b.join(filename));
        assert!(a.is_ok() && b.is_ok());
        assert_eq!(a.ok(), b.ok(), "{filename} must be byte-identical");
    }
}

#[test]
fn observe_source_bytes_resolves_embedded_en_pack_without_source_path() -> Result<(), String> {
    let source = b"+++ toml\nlocale = \"en\"\n\n+++ faber\nlet integer x \xE2\x86\x90 1\n";
    let sha = handroll::sha256_hex(source);
    let trace = observe_source_bytes("inline-en.fab", "en", source, &sha, None, None)?;
    assert_eq!(trace.status, TraceStatus::Observed);
    assert_eq!(
        trace.lexer_error_count, 0,
        "unexpected lex errors: {:?}",
        trace.observed_diagnostics
    );
    assert_eq!(
        trace.parse_error_count, 0,
        "unexpected parse errors: {:?}",
        trace.observed_diagnostics
    );
    Ok(())
}

#[test]
fn observe_source_bytes_normalizes_diagnostic_id_and_analyzes_real_case() -> Result<(), String> {
    let rel = "corpus/reference/case/sections/program-and-tests.fab";
    let abs = repo_root().join(rel);
    let raw = fs::read(&abs).map_err(|error| error.to_string())?;
    let sha = handroll::sha256_hex(&raw);
    let lib = repo_root().join("native");
    let trace = observe_source_bytes(rel, "en", &raw, &sha, Some(&abs), Some(&lib))?;
    assert_eq!(trace.status, TraceStatus::Observed);
    assert!(trace.analyze_ran);
    assert!(trace.hir_available);

    let bad_source =
        b"+++ toml\nlocale = \"en\"\n\n+++ faber\nlet x \xE2\x86\x90 1 \xE2\x89\xA0 2\n";
    let bad_sha = handroll::sha256_hex(bad_source);
    let bad_trace = observe_source_bytes("bad.fab", "en", bad_source, &bad_sha, None, None)?;
    assert!(
        bad_trace
            .observed_diagnostics
            .iter()
            .filter_map(|diag| diag.diagnostic_id.as_deref())
            .all(|id| id.starts_with('E') || id.starts_with('W') || id.starts_with('I')),
        "diagnostic_id should match id.to_string(): {:?}",
        bad_trace.observed_diagnostics
    );
    Ok(())
}
