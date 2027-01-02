//! Real-fixture and invariant tests for `native_roundtrip::controls`.
//!
//! Uses real `corpus/reference` snapshots and `crates/faber-corpus/fixtures/native_roundtrip/`
//! only (no embedded Faber programs in Rust). Generated fault artifacts are written strictly
//! under `tempfile::tempdir()` outside tracked source.

use super::{
    BaselineControlInput, CONTROLS_SCHEMA_VERSION, ControlKind, ControlPayload,
    DEFAULT_INTERRUPTED_SIGNAL, DEFAULT_TIMEOUT_DEADLINE_MS, ExpectedFailureCategory,
    HIR_MUTATION_PROBE_FIXTURE_REL, HirMutationProbeSpec, ProbeVerdict,
    SYNTHETIC_EXTRA_ROW_CASE_ID, SYNTHETIC_EXTRA_ROW_PATH, TransportFaultKind, analyze_for_probe,
    build_control_suite_with_rows, evaluate_emission_against_probe, extract_function_return_string,
    header_only_return_text, is_source_echo, load_control_seeds, mutate_hir_scalar_return,
    mutate_value_same_layout, run_hir_mutation_probe, stale_sha256_digest, write_control_suite,
};
use crate::native_roundtrip::outcome::OutcomeKind;
use crate::native_roundtrip::reference::is_sha256_hex;
use crate::native_roundtrip::snapshot::{
    BaselineOptions, BaselineResultRow, RESULTS_FILE, SNAPSHOT_FILE, SnapshotMetadata,
    VerifyOptions, capture_baseline, verify_snapshot,
};
use radix::module::driver::split_frontmatter;
use std::collections::BTreeSet;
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

fn probe_fixture_path() -> PathBuf {
    repo_root().join(HIR_MUTATION_PROBE_FIXTURE_REL)
}

fn capture_single_case(out_dir: &Path, case_path: &str) -> Result<BaselineControlInput, String> {
    capture_baseline(&BaselineOptions {
        suite: suite_path(),
        out_dir: out_dir.to_path_buf(),
        case_filter: Some(PathBuf::from(case_path)),
        library_home: Some(library_home()),
        jobs: 1,
    })?;
    let root = repo_root();
    let manifest_bytes = fs::read(out_dir.join("manifest.jsonl")).map_err(|err| err.to_string())?;
    let results_bytes = fs::read(out_dir.join(RESULTS_FILE)).map_err(|err| err.to_string())?;
    let manifest_text = std::str::from_utf8(&manifest_bytes).map_err(|err| err.to_string())?;
    let results_text = std::str::from_utf8(&results_bytes).map_err(|err| err.to_string())?;
    let inv: crate::native_roundtrip::inventory::InventoryEntry =
        serde_json::from_str(manifest_text.trim()).map_err(|err| err.to_string())?;
    let row: BaselineResultRow =
        serde_json::from_str(results_text.trim()).map_err(|err| err.to_string())?;
    let source_text = fs::read_to_string(root.join(case_path)).map_err(|err| err.to_string())?;
    let raw_program = read_blob_text(out_dir, row.raw_program.as_ref())?;
    let reconstructed = read_blob_text(out_dir, row.reconstructed.as_ref())?;
    let canonical = read_blob_text(out_dir, row.canonical.as_ref())?;
    Ok(BaselineControlInput {
        inventory: inv,
        row,
        source_text,
        raw_program,
        reconstructed,
        canonical,
    })
}

fn read_blob_text(
    baseline_dir: &Path,
    blob: Option<&crate::native_roundtrip::normalize::BlobRef>,
) -> Result<Option<String>, String> {
    let Some(blob_ref) = blob else {
        return Ok(None);
    };
    let text =
        fs::read_to_string(baseline_dir.join(&blob_ref.blob)).map_err(|err| err.to_string())?;
    Ok(Some(text))
}

#[test]
fn control_kind_table_is_complete_and_unique() {
    let mut names = BTreeSet::new();
    let mut categories = BTreeSet::new();
    assert_eq!(ControlKind::ALL.len(), 10);
    for kind in ControlKind::ALL {
        assert!(names.insert(kind.as_str()));
        assert!(categories.insert(kind.expected_failure()));
    }
    assert_eq!(
        ControlKind::Clean.expected_failure(),
        ExpectedFailureCategory::Pass
    );
}

#[test]
fn stale_sha256_digest_flips_nibble_and_rejects_malformed_input() -> Result<(), String> {
    let original = "0".repeat(64);
    let stale = stale_sha256_digest(&original)?;
    assert_ne!(stale, original);
    assert!(is_sha256_hex(&stale));
    assert_eq!(&stale[1..], &original[1..]);

    let all_f = "f".repeat(64);
    let stale_f = stale_sha256_digest(&all_f)?;
    assert_ne!(stale_f, all_f);
    assert!(is_sha256_hex(&stale_f));
    assert_eq!(&stale_f[1..], &all_f[1..]);

    assert!(stale_sha256_digest("not-a-sha").is_err());
    assert!(stale_sha256_digest(&"A".repeat(64)).is_err());
    Ok(())
}

#[test]
fn builds_all_ten_controls_from_real_a6_baselines_with_minimal_deltas() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|err| err.to_string())?;
    let emitted_dir = temp.path().join("emitted-baseline");
    let reject_dir = temp.path().join("reject-baseline");

    let emitted = capture_single_case(
        &emitted_dir,
        "corpus/reference/case/sections/program-and-tests.fab",
    )?;
    let reject = capture_single_case(
        &reject_dir,
        "corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab",
    )?;

    assert_eq!(emitted.row.judged.outcome, OutcomeKind::Emitted);
    assert_eq!(reject.row.judged.outcome, OutcomeKind::ExpectedReject);

    let baseline_paths = vec![emitted.row.path.clone(), reject.row.path.clone()];
    let controls = build_control_suite_with_rows(&emitted, &reject, &baseline_paths, 2)?;
    assert_eq!(controls.len(), ControlKind::ALL.len());

    let baseline_doc = emitted
        .reconstructed
        .as_deref()
        .ok_or_else(|| "missing reconstructed document".to_owned())?;
    let baseline_doc_sha = handroll::sha256_hex(baseline_doc.as_bytes());

    for (control, expected_kind) in controls.iter().zip(ControlKind::ALL.iter()) {
        assert_eq!(control.schema, CONTROLS_SCHEMA_VERSION);
        assert_eq!(control.kind, *expected_kind);
        assert_eq!(control.name, expected_kind.as_str());
        assert_eq!(control.expected_failure, expected_kind.expected_failure());
        assert_eq!(
            control.is_clean_control,
            *expected_kind == ControlKind::Clean
        );

        match &control.payload {
            ControlPayload::Document {
                text,
                sha256,
                bytes,
                expected_baseline_sha256,
                value_edit,
                ..
            } => {
                assert_eq!(*bytes, text.len());
                assert_eq!(*sha256, handroll::sha256_hex(text.as_bytes()));
                assert_eq!(expected_baseline_sha256, &baseline_doc_sha);
                match control.kind {
                    ControlKind::Clean => {
                        assert_eq!(text, baseline_doc);
                        assert!(value_edit.is_none());
                    }
                    ControlKind::ChangedValueSameLayout => {
                        let edit = value_edit
                            .as_ref()
                            .ok_or_else(|| "missing value_edit metadata".to_owned())?;
                        assert_eq!(text.len(), baseline_doc.len());
                        assert_eq!(text.lines().count(), baseline_doc.lines().count());
                        let diff_offsets: Vec<usize> = baseline_doc
                            .as_bytes()
                            .iter()
                            .zip(text.as_bytes().iter())
                            .enumerate()
                            .filter_map(|(idx, (left, right))| (left != right).then_some(idx))
                            .collect();
                        assert_eq!(diff_offsets, vec![edit.byte_offset]);
                        assert_ne!(edit.original, edit.replacement);
                        assert!(edit.original.is_ascii_digit());
                        assert!(edit.replacement.is_ascii_digit());
                        // Confirm the mutated file still preserves frontmatter and parses cleanly.
                        let split = split_frontmatter(text).map_err(|err| err.to_string())?;
                        assert!(split.has_program);
                    }
                    ControlKind::HeaderOnlyReturn => {
                        assert!(text.len() < baseline_doc.len());
                        assert!(baseline_doc.starts_with(text));
                        assert!(
                            !text
                                .lines()
                                .any(|line| line.trim_end_matches('\r') == "+++ faber")
                        );
                        assert!(
                            split_frontmatter(text)
                                .ok()
                                .is_none_or(|split| !split.has_program)
                        );
                    }
                    ControlKind::SourceEcho => {
                        assert_eq!(text, &emitted.source_text);
                        assert_eq!(sha256, &emitted.inventory.input_sha256);
                        assert!(is_source_echo(&emitted.source_text, text));
                    }
                    _ => return Err(format!("unexpected document payload for {}", control.name)),
                }
            }
            ControlPayload::Diagnostic {
                original_code,
                replacement_code,
                baseline_outcome,
                mutated_outcome,
                ..
            } => {
                assert_eq!(control.kind, ControlKind::WrongDiagnostic);
                assert_ne!(original_code, replacement_code);
                assert_eq!(baseline_outcome.outcome, OutcomeKind::ExpectedReject);
                assert_eq!(mutated_outcome.outcome, OutcomeKind::UnexpectedReject);
                assert_eq!(
                    baseline_outcome.source_diagnostics.len(),
                    mutated_outcome.source_diagnostics.len()
                );
                let orig = &baseline_outcome.source_diagnostics[0];
                let mutd = &mutated_outcome.source_diagnostics[0];
                assert_eq!(orig.severity, mutd.severity);
                assert_eq!(orig.phase, mutd.phase);
                assert_eq!(orig.span, mutd.span);
                assert_eq!(orig.line, mutd.line);
                assert_eq!(orig.args, mutd.args);
                assert_ne!(orig.code, mutd.code);
                assert_eq!(mutd.code.as_deref(), Some(replacement_code.as_str()));
                assert_eq!(baseline_outcome.warnings, mutated_outcome.warnings);
                assert_eq!(baseline_outcome.input_sha256, mutated_outcome.input_sha256);
            }
            ControlPayload::StaleHash {
                field,
                baseline_sha256,
                stale_sha256,
                mutated_row,
                ..
            } => {
                assert_eq!(control.kind, ControlKind::StaleHash);
                assert_eq!(field, "raw_program.sha256");
                assert_ne!(baseline_sha256, stale_sha256);
                assert!(is_sha256_hex(stale_sha256));
                assert_eq!(mutated_row.input_sha256, emitted.row.input_sha256);
                assert_eq!(mutated_row.reconstructed, emitted.row.reconstructed);
                assert_eq!(mutated_row.canonical, emitted.row.canonical);
                assert_eq!(mutated_row.judged, emitted.row.judged);
                let raw_orig = emitted
                    .row
                    .raw_program
                    .as_ref()
                    .ok_or_else(|| "missing baseline raw_program".to_owned())?;
                let raw_mut = mutated_row
                    .raw_program
                    .as_ref()
                    .ok_or_else(|| "missing mutated raw_program".to_owned())?;
                assert_eq!(raw_mut.blob, raw_orig.blob);
                assert_eq!(raw_mut.bytes, raw_orig.bytes);
                assert_eq!(raw_mut.sha256, *stale_sha256);

                // Prove A6 verify_snapshot fails closed on this stale hash even after updating
                // results_sha256 in snapshot.json.
                let tampered_dir = temp.path().join("stale-hash-snapshot");
                copy_dir_all(&emitted_dir, &tampered_dir)?;
                let mut line = serde_json::to_string(mutated_row).map_err(|err| err.to_string())?;
                line.push('\n');
                let new_results_sha = handroll::sha256_hex(line.as_bytes());
                fs::write(tampered_dir.join(RESULTS_FILE), line).map_err(|err| err.to_string())?;
                let snap_bytes =
                    fs::read(tampered_dir.join(SNAPSHOT_FILE)).map_err(|err| err.to_string())?;
                let mut meta: SnapshotMetadata =
                    serde_json::from_slice(&snap_bytes).map_err(|err| err.to_string())?;
                meta.results_sha256 = new_results_sha;
                let mut meta_json =
                    serde_json::to_string_pretty(&meta).map_err(|err| err.to_string())?;
                meta_json.push('\n');
                fs::write(tampered_dir.join(SNAPSHOT_FILE), meta_json)
                    .map_err(|err| err.to_string())?;
                assert!(
                    verify_snapshot(
                        &tampered_dir,
                        &VerifyOptions {
                            offline: true,
                            ..VerifyOptions::default()
                        },
                    )
                    .is_err()
                );
            }
            ControlPayload::DroppedRow {
                baseline_count,
                dropped_path,
                remaining_paths,
                ..
            } => {
                assert_eq!(control.kind, ControlKind::DroppedRow);
                assert_eq!(*baseline_count, 2);
                assert_eq!(dropped_path, &emitted.row.path);
                assert_eq!(remaining_paths, &vec![reject.row.path.clone()]);
                assert!(!remaining_paths.contains(dropped_path));
            }
            ControlPayload::ExtraRow {
                baseline_count,
                extra_inventory,
                extra_row,
            } => {
                assert_eq!(control.kind, ControlKind::ExtraRow);
                assert_eq!(*baseline_count, 2);
                assert_eq!(extra_inventory.path, SYNTHETIC_EXTRA_ROW_PATH);
                assert_eq!(extra_inventory.case_id, SYNTHETIC_EXTRA_ROW_CASE_ID);
                assert_eq!(extra_row.path, SYNTHETIC_EXTRA_ROW_PATH);
                assert_eq!(extra_row.case_id, SYNTHETIC_EXTRA_ROW_CASE_ID);
                assert_eq!(extra_row.judged.path, SYNTHETIC_EXTRA_ROW_PATH);
                assert!(!baseline_paths.contains(&extra_row.path));
            }
            ControlPayload::TransportFault {
                path,
                fault,
                deadline_ms,
                signal,
                ..
            } => {
                assert_eq!(path, &emitted.row.path);
                match control.kind {
                    ControlKind::Timeout => {
                        assert_eq!(*fault, TransportFaultKind::Timeout);
                        assert_eq!(*deadline_ms, Some(DEFAULT_TIMEOUT_DEADLINE_MS));
                        assert!(signal.is_none());
                    }
                    ControlKind::Interrupted => {
                        assert_eq!(*fault, TransportFaultKind::Interrupted);
                        assert!(deadline_ms.is_none());
                        assert_eq!(signal.as_deref(), Some(DEFAULT_INTERRUPTED_SIGNAL));
                    }
                    _ => return Err(format!("unexpected transport payload for {}", control.name)),
                }
            }
        }
    }

    // Materialize generated fault suite outside tracked source.
    let faults_out = temp.path().join("generated-faults");
    let manifest_path = write_control_suite(&faults_out, &controls)?;
    assert!(manifest_path.is_file());
    for kind in ControlKind::ALL {
        assert!(
            faults_out
                .join("controls")
                .join(kind.as_str())
                .join("control.json")
                .is_file()
        );
    }

    // Verify helper fails closed on header-less input and on single-case missing reject seed.
    assert!(
        header_only_return_text(
            emitted
                .raw_program
                .as_deref()
                .ok_or_else(|| "missing raw_program".to_owned())?
        )
        .is_err()
    );
    assert!(load_control_seeds(&emitted_dir, &repo_root()).is_err());

    // Verify 3-path suite keeps non-seed rows in dropped_row (only 1 row dropped, 2 remain),
    // and fails closed when baseline_paths.len() != baseline_row_count.
    let third_path = "corpus/reference/case/other/third.fab".to_owned();
    let three_paths = vec![
        emitted.row.path.clone(),
        third_path.clone(),
        reject.row.path.clone(),
    ];
    let three_controls = build_control_suite_with_rows(&emitted, &reject, &three_paths, 3)?;
    let dropped_three = three_controls
        .iter()
        .find(|control| control.kind == ControlKind::DroppedRow)
        .ok_or_else(|| "missing dropped_row control in 3-path suite".to_owned())?;
    match &dropped_three.payload {
        ControlPayload::DroppedRow {
            baseline_count,
            dropped_path,
            remaining_paths,
            ..
        } => {
            assert_eq!(*baseline_count, 3);
            assert_eq!(dropped_path, &emitted.row.path);
            assert_eq!(remaining_paths.len(), 2);
            assert_eq!(remaining_paths, &vec![third_path, reject.row.path.clone()]);
            assert!(!remaining_paths.contains(dropped_path));
        }
        _ => return Err("unexpected payload for dropped_row in 3-path suite".to_owned()),
    }

    // Fail closed when baseline_paths.len() disagrees with baseline_row_count.
    assert!(build_control_suite_with_rows(&emitted, &reject, &baseline_paths, 3).is_err());
    assert!(build_control_suite_with_rows(&emitted, &reject, &three_paths, 2).is_err());

    // Verify build_control_suite forwards seeds.baseline_paths rather than just seed paths.
    let snap_bytes = fs::read(emitted_dir.join(SNAPSHOT_FILE)).map_err(|err| err.to_string())?;
    let metadata: SnapshotMetadata =
        serde_json::from_slice(&snap_bytes).map_err(|err| err.to_string())?;
    let seed_set = super::ControlSeedSet {
        emitted,
        reject,
        metadata,
        baseline_paths: three_paths,
        baseline_row_count: 3,
    };
    let suite_from_seeds = super::build_control_suite(&seed_set)?;
    let dropped_from_seeds = suite_from_seeds
        .iter()
        .find(|control| control.kind == ControlKind::DroppedRow)
        .ok_or_else(|| "missing dropped_row control from seed set".to_owned())?;
    match &dropped_from_seeds.payload {
        ControlPayload::DroppedRow {
            baseline_count,
            remaining_paths,
            ..
        } => {
            assert_eq!(*baseline_count, 3);
            assert_eq!(remaining_paths.len(), 2);
        }
        _ => return Err("unexpected payload for dropped_row from seed set".to_owned()),
    }

    Ok(())
}

#[test]
fn hir_mutation_probe_edits_target_preserves_control_and_rejects_echo() -> Result<(), String> {
    let fixture_path = probe_fixture_path();
    let source_text = fs::read_to_string(&fixture_path).map_err(|err| err.to_string())?;
    let source_sha_before = handroll::sha256_hex(source_text.as_bytes());
    let spec = HirMutationProbeSpec::default_add_one();
    let lib_home = library_home();

    let report = run_hir_mutation_probe(&fixture_path, &source_text, &lib_home, &spec)?;
    let source_sha_after = handroll::sha256_hex(source_text.as_bytes());
    assert_eq!(source_sha_before, source_sha_after);
    assert_eq!(report.input_sha256, source_sha_before);
    assert_eq!(report.edited_site_count, 1);
    assert_ne!(
        report.baseline_emitted_sha256,
        report.mutated_emitted_sha256
    );
    assert_eq!(
        report.inspection.verdict,
        ProbeVerdict::PassedGenuineEmission
    );
    assert!(!report.inspection.echoed_source_bytes);
    assert!(report.inspection.reanalyzed_clean);
    assert_eq!(report.inspection.observed_target_value, Some(4));
    assert_eq!(report.inspection.observed_control_value, Some(3));

    // Confirm string literal "3" in `control_label` remained untouched via HIR re-analysis.
    let wrapped_mutated = format!(
        "{}+++ faber\n{}\n",
        header_only_return_text(&source_text)?,
        report.mutated_emitted_body
    );
    let (_, _, _, mutated_analysis) =
        analyze_for_probe(&fixture_path, &wrapped_mutated, &lib_home)?;
    assert_eq!(
        extract_function_return_string(
            &mutated_analysis.hir,
            &mutated_analysis.interner,
            "control_label"
        )?,
        "3"
    );

    // 1. Exact source echo must be rejected.
    let exact_echo = evaluate_emission_against_probe(
        &fixture_path,
        &source_text,
        &report.baseline_emitted_body,
        &source_text,
        &lib_home,
        &spec,
    )?;
    assert_eq!(exact_echo.verdict, ProbeVerdict::RejectedSourceEcho);
    assert!(exact_echo.echoed_source_bytes);

    // 2. Baseline emitted body (canonical match to source!) must be rejected as source echo.
    let canonical_echo = evaluate_emission_against_probe(
        &fixture_path,
        &source_text,
        &report.baseline_emitted_body,
        &report.baseline_emitted_body,
        &lib_home,
        &spec,
    )?;
    assert_eq!(canonical_echo.verdict, ProbeVerdict::RejectedSourceEcho);

    // 3. Reformatted echo (different raw bytes, canonical equivalence passes, target still 3)
    // must STILL be rejected as source echo.
    let reformatted_echo = format!("{}\n\n", report.baseline_emitted_body);
    let reformatted_check = evaluate_emission_against_probe(
        &fixture_path,
        &source_text,
        &report.baseline_emitted_body,
        &reformatted_echo,
        &lib_home,
        &spec,
    )?;
    assert_eq!(reformatted_check.verdict, ProbeVerdict::RejectedSourceEcho);
    assert_eq!(reformatted_check.observed_target_value, Some(3));

    // 4. Mutating both target AND control (simulating a naive global 3 -> 4 rewrite) fails.
    let (_, emit_pack, _, mut analysis) =
        analyze_for_probe(&fixture_path, &source_text, &lib_home)?;
    let (session, _, _, _) = analyze_for_probe(&fixture_path, &source_text, &lib_home)?;
    let mut bad_hir = analysis.hir.clone();
    mutate_hir_scalar_return(&mut bad_hir, &analysis.interner, &spec)?;
    let control_spec = HirMutationProbeSpec {
        source_name: spec.source_name.clone(),
        target_function: "control".to_owned(),
        expected_value: 3,
        replacement_value: 4,
        control_function: None,
        control_value: None,
    };
    mutate_hir_scalar_return(&mut bad_hir, &analysis.interner, &control_spec)?;
    radix::hir::presentation_witness::normalize_presentation_witnesses(
        &analysis.hir,
        &mut analysis.presentation,
        &analysis.types,
    );
    let bad_body = super::emit_hir_with_context(&session, &emit_pack, &analysis, &bad_hir)?;
    let bad_check = evaluate_emission_against_probe(
        &fixture_path,
        &source_text,
        &report.baseline_emitted_body,
        &bad_body,
        &lib_home,
        &spec,
    )?;
    assert_eq!(bad_check.verdict, ProbeVerdict::RejectedWrongValue);
    assert_eq!(bad_check.observed_target_value, Some(4));
    assert_eq!(bad_check.observed_control_value, Some(4));

    // 5. Invalid/truncated emission fails closed with RejectedInvalidEmission.
    let invalid_body = header_only_return_text(&source_text)?;
    let invalid_check = evaluate_emission_against_probe(
        &fixture_path,
        &source_text,
        &report.baseline_emitted_body,
        &invalid_body,
        &lib_home,
        &spec,
    )?;
    assert_eq!(invalid_check.verdict, ProbeVerdict::RejectedInvalidEmission);

    // 6. Fail-closed mutate_hir_scalar_return checks.
    let mut probe_hir = mutated_analysis.hir.clone();
    let wrong_expected = HirMutationProbeSpec {
        expected_value: 99,
        ..spec.clone()
    };
    assert!(
        mutate_hir_scalar_return(&mut probe_hir, &mutated_analysis.interner, &wrong_expected)
            .is_err()
    );
    let missing_fn = HirMutationProbeSpec {
        target_function: "does_not_exist".to_owned(),
        ..spec
    };
    assert!(
        mutate_hir_scalar_return(&mut probe_hir, &mutated_analysis.interner, &missing_fn).is_err()
    );

    Ok(())
}

#[test]
fn mutate_value_same_layout_skips_frontmatter_comments_and_strings() -> Result<(), String> {
    let fixture_text = fs::read_to_string(probe_fixture_path()).map_err(|err| err.to_string())?;
    let (mutated, edit) = mutate_value_same_layout(&fixture_text)?;
    assert_eq!(mutated.len(), fixture_text.len());
    assert_eq!(mutated.lines().count(), fixture_text.lines().count());
    assert_eq!(edit.original, '3');
    assert_eq!(edit.replacement, '4');
    // Only the single integer literal in `target()` changed; `control()` and `"3"` stayed intact.
    let (_, _, _, orig_analysis) =
        analyze_for_probe(&probe_fixture_path(), &fixture_text, &library_home())?;
    let (_, _, _, mut_analysis) =
        analyze_for_probe(&probe_fixture_path(), &mutated, &library_home())?;
    assert_eq!(
        super::extract_function_return_int(&orig_analysis.hir, &orig_analysis.interner, "target")?,
        3
    );
    assert_eq!(
        super::extract_function_return_int(&mut_analysis.hir, &mut_analysis.interner, "target")?,
        4
    );
    assert_eq!(
        super::extract_function_return_int(&mut_analysis.hir, &mut_analysis.interner, "control")?,
        3
    );
    assert_eq!(
        extract_function_return_string(&mut_analysis.hir, &mut_analysis.interner, "control_label")?,
        "3"
    );
    Ok(())
}

fn copy_dir_all(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|err| err.to_string())?;
    for entry in fs::read_dir(src).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        let ty = entry.file_type().map_err(|err| err.to_string())?;
        let target = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), &target).map_err(|err| err.to_string())?;
        }
    }
    Ok(())
}

#[test]
fn find_mutable_decimal_digit_skips_backtick_and_byte_literals() -> Result<(), String> {
    let body = "let s ← `template 999`\nlet b ← |1234|\nlet n ← 42\n";
    let offset = super::find_mutable_decimal_digit(body)
        .ok_or_else(|| "expected mutable decimal digit".to_owned())?;
    assert_eq!(body.as_bytes()[offset], b'2');
    assert_eq!(&body[offset - 1..=offset], "42");
    Ok(())
}

#[test]
fn find_faber_program_span_ignores_section_marker_inside_multiline_literal() -> Result<(), String> {
    let doc = "+++ toml\nlocale = \"en\"\n\n+++ faber\nlet s ← «\n+++ fake\n»\nlet n ← 7\n+++ faber test\n";
    let (start, end) = super::find_faber_program_span(doc)?;
    let span = &doc[start..end];
    assert!(span.contains("let n ← 7"), "span was truncated: {span:?}");
    assert!(
        !span.contains("+++ faber test"),
        "span spilled into test: {span:?}"
    );
    Ok(())
}
