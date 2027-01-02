//! Real-fixture, replay-determinism, tamper-detection, and eligibility tests for
//! `native_roundtrip::snapshot`.
//!
//! Uses real `corpus/reference` fixtures only (no embedded Faber source strings).

use super::{
    BaselineEligibility, BaselineOptions, BaselineResultRow, MANIFEST_FILE, RESULTS_FILE,
    RUN_META_FILE, SNAPSHOT_FILE, SnapshotMetadata, SnapshotOptions, VerifyOptions,
    capture_baseline, capture_rows_in_process, compare_snapshots, compute_eligibility, parse_jsonl,
    scrub_reason_paths, serialize_jsonl, verify_snapshot,
};
use crate::native_roundtrip::inventory::{
    InventoryDiscrepancy, InventoryEntry, ReconciliationReport, run_inventory,
};
use crate::native_roundtrip::outcome::{NormalizationStatus, OutcomeKind};
use crate::native_roundtrip::reference::resolve_cases_root;
use crate::native_roundtrip::shard::{BaselineShardOptions, run_baseline_shard};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn suite_path() -> PathBuf {
    repo_root().join("corpus/reference")
}

fn capture_fixture(
    out_dir: &Path,
    case_path: &str,
) -> Result<(super::BaselineReport, BaselineResultRow), String> {
    let report = capture_baseline(&BaselineOptions {
        suite: suite_path(),
        out_dir: out_dir.to_path_buf(),
        case_filter: Some(PathBuf::from(case_path)),
        library_home: None,
        formatter_bin: None,
        jobs: 1,
    })?;
    let bytes = fs::read(out_dir.join(RESULTS_FILE)).map_err(|error| error.to_string())?;
    let rows: Vec<BaselineResultRow> = parse_jsonl(&bytes, RESULTS_FILE)?;
    assert_eq!(rows.len(), 1);
    let row = rows
        .first()
        .cloned()
        .ok_or_else(|| format!("missing result row for {case_path}"))?;
    Ok((report, row))
}

fn read_metadata(dir: &Path) -> Result<SnapshotMetadata, String> {
    let bytes = fs::read(dir.join(SNAPSHOT_FILE)).map_err(|error| error.to_string())?;
    serde_json::from_slice(&bytes).map_err(|error| error.to_string())
}

fn write_metadata(dir: &Path, meta: &SnapshotMetadata) -> Result<(), String> {
    let mut json = serde_json::to_string_pretty(meta).map_err(|error| error.to_string())?;
    json.push('\n');
    fs::write(dir.join(SNAPSHOT_FILE), json).map_err(|error| error.to_string())
}

#[test]
fn captures_and_verifies_real_positive_test_only_and_reject_fixtures() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;

    // 1. English positive mixed program + test
    let pos_dir = temp.path().join("positive");
    let (pos_report, pos_row) = capture_fixture(
        &pos_dir,
        "corpus/reference/case/sections/program-and-tests.fab",
    )?;
    assert_eq!(pos_row.judged.outcome, OutcomeKind::Emitted);
    assert!(pos_row.has_program && pos_row.has_test_section && !pos_row.test_only);
    assert!(
        pos_row
            .program_flags
            .is_some_and(|flags| flags.all_passed())
    );
    assert!(pos_row.test_flags.is_some_and(|flags| flags.all_passed()));
    assert!(pos_row.raw_program.is_some());
    assert!(pos_row.raw_test.is_some());
    assert!(pos_row.reconstructed.is_some());
    assert!(pos_row.canonical.is_some());
    assert!(pos_row.canonical_program_reemitted);
    assert!(pos_row.canonical_test_reemitted);
    assert_eq!(
        pos_row.judged.normalization_status,
        Some(NormalizationStatus::Succeeded)
    );
    assert!(pos_dir.join(RUN_META_FILE).is_file());
    assert_eq!(
        pos_report.metadata.eligibility,
        BaselineEligibility::DiagnosticOnlyRed
    );
    assert!(
        pos_report
            .metadata
            .eligibility_blockers
            .iter()
            .any(|blocker| blocker == "partial --case filter")
    );
    // snapshot.json must contain zero absolute paths, timestamps, or timings.
    let snap_text =
        fs::read_to_string(pos_dir.join(SNAPSHOT_FILE)).map_err(|error| error.to_string())?;
    let root_str = repo_root()
        .canonicalize()
        .map_err(|error| error.to_string())?
        .display()
        .to_string();
    assert!(!snap_text.contains(&root_str));
    assert!(!snap_text.contains("elapsed_ms"));
    assert!(!snap_text.contains("started_unix_secs"));

    let verified_online = verify_snapshot(&pos_dir, &VerifyOptions::default())?;
    assert_eq!(verified_online.case_count, 1);
    assert!(verified_online.blob_count >= 3);
    assert!(!verified_online.offline);
    let verified_offline = verify_snapshot(
        &pos_dir,
        &VerifyOptions {
            offline: true,
            ..VerifyOptions::default()
        },
    )?;
    assert!(verified_offline.offline);

    // 2. Latin test-only positive fixture
    let test_only_dir = temp.path().join("test-only");
    let (_, test_only_row) = capture_fixture(
        &test_only_dir,
        "corpus/reference/case/tensor/host-tensor-test.fab",
    )?;
    assert_eq!(test_only_row.locale, "la");
    assert!(test_only_row.test_only);
    assert_eq!(test_only_row.judged.outcome, OutcomeKind::Emitted);
    assert!(test_only_row.program_flags.is_none());
    assert!(
        test_only_row
            .test_flags
            .is_some_and(|flags| flags.all_passed())
    );
    assert!(test_only_row.raw_program.is_none());
    assert!(test_only_row.raw_test.is_some());
    assert!(test_only_row.canonical.is_some());
    assert!(!test_only_row.canonical_program_reemitted);
    assert!(test_only_row.canonical_test_reemitted);
    verify_snapshot(&test_only_dir, &VerifyOptions::default())?;

    // 3. Expected source reject fixture
    let reject_dir = temp.path().join("reject");
    let (_, reject_row) = capture_fixture(
        &reject_dir,
        "corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab",
    )?;
    assert_eq!(reject_row.judged.outcome, OutcomeKind::ExpectedReject);
    assert!(reject_row.raw_program.is_none());
    assert!(reject_row.canonical.is_none());
    assert!(!reject_row.canonical_program_reemitted);
    assert!(!reject_row.canonical_test_reemitted);
    verify_snapshot(&reject_dir, &VerifyOptions::default())?;

    Ok(())
}

#[test]
fn two_fresh_runs_are_byte_identical_under_compare_snapshots() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let dir_a = temp.path().join("run-a");
    let dir_b = temp.path().join("run-b");
    let case_path = "corpus/reference/case/sections/program-and-tests.fab";

    capture_fixture(&dir_a, case_path)?;
    capture_fixture(&dir_b, case_path)?;
    compare_snapshots(&dir_a, &dir_b)?;

    Ok(())
}

#[test]
fn baseline_refuses_to_overwrite_existing_output_path() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let existing_dir = temp.path().join("already-here");
    fs::create_dir(&existing_dir).map_err(|error| error.to_string())?;

    let err = capture_baseline(&BaselineOptions {
        suite: suite_path(),
        out_dir: existing_dir,
        case_filter: Some(PathBuf::from(
            "corpus/reference/case/sections/program-and-tests.fab",
        )),
        library_home: None,
        formatter_bin: None,
        jobs: 1,
    });
    assert!(err.is_err());

    let existing_file = temp.path().join("existing-file");
    fs::write(&existing_file, b"keep").map_err(|error| error.to_string())?;
    let file_err = capture_baseline(&BaselineOptions {
        suite: suite_path(),
        out_dir: existing_file,
        case_filter: Some(PathBuf::from(
            "corpus/reference/case/sections/program-and-tests.fab",
        )),
        library_home: None,
        formatter_bin: None,
        jobs: 1,
    });
    assert!(file_err.is_err());

    Ok(())
}

#[test]
fn verify_fails_closed_on_missing_and_tampered_blobs() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let case_path = "corpus/reference/case/sections/program-and-tests.fab";

    // Missing blob
    let missing_dir = temp.path().join("missing-blob");
    let (_, row) = capture_fixture(&missing_dir, case_path)?;
    let canon_rel = row
        .canonical
        .as_ref()
        .ok_or_else(|| "missing canonical blob".to_owned())?
        .blob
        .clone();
    let relocated = temp.path().join("moved-aside.fab");
    fs::rename(missing_dir.join(&canon_rel), &relocated).map_err(|error| error.to_string())?;
    assert!(
        verify_snapshot(&missing_dir, &VerifyOptions::default())
            .err()
            .is_some_and(|msg| msg.contains("cannot read canonical blob"))
    );

    // Edited blob bytes
    let edited_dir = temp.path().join("edited-blob");
    let (_, row) = capture_fixture(&edited_dir, case_path)?;
    let canon_blob = row
        .canonical
        .as_ref()
        .ok_or_else(|| "missing canonical blob".to_owned())?;
    let blob_path = edited_dir.join(&canon_blob.blob);
    let mut content = fs::read_to_string(&blob_path).map_err(|error| error.to_string())?;
    content.push('\n');
    fs::write(&blob_path, content).map_err(|error| error.to_string())?;
    assert!(verify_snapshot(&edited_dir, &VerifyOptions::default()).is_err());

    // Edited hash inside results.jsonl (with matching results_sha256)
    let bad_hash_dir = temp.path().join("edited-hash");
    capture_fixture(&bad_hash_dir, case_path)?;
    let results_bytes =
        fs::read(bad_hash_dir.join(RESULTS_FILE)).map_err(|error| error.to_string())?;
    let mut rows: Vec<BaselineResultRow> = parse_jsonl(&results_bytes, RESULTS_FILE)?;
    if let Some(canon) = rows.first_mut().and_then(|r| r.canonical.as_mut()) {
        canon.sha256 = "0".repeat(64);
    }
    let updated_bytes = serialize_jsonl(&rows, "result row")?;
    let updated_sha = handroll::sha256_hex(&updated_bytes);
    fs::write(bad_hash_dir.join(RESULTS_FILE), &updated_bytes)
        .map_err(|error| error.to_string())?;
    let mut meta = read_metadata(&bad_hash_dir)?;
    meta.results_sha256 = updated_sha;
    write_metadata(&bad_hash_dir, &meta)?;
    assert!(verify_snapshot(&bad_hash_dir, &VerifyOptions::default()).is_err());

    Ok(())
}

#[test]
fn verify_fails_closed_on_duplicate_ids_in_manifest_and_results() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let case_path = "corpus/reference/case/sections/program-and-tests.fab";

    // Duplicate ID in manifest.jsonl
    let dup_manifest = temp.path().join("dup-manifest");
    capture_fixture(&dup_manifest, case_path)?;
    let manifest_bytes =
        fs::read(dup_manifest.join(MANIFEST_FILE)).map_err(|error| error.to_string())?;
    let mut entries: Vec<InventoryEntry> = parse_jsonl(&manifest_bytes, MANIFEST_FILE)?;
    let first = entries
        .first()
        .cloned()
        .ok_or_else(|| "missing manifest entry".to_owned())?;
    entries.push(first);
    let updated_manifest = serialize_jsonl(&entries, "manifest row")?;
    fs::write(dup_manifest.join(MANIFEST_FILE), &updated_manifest)
        .map_err(|error| error.to_string())?;
    let mut meta = read_metadata(&dup_manifest)?;
    meta.manifest_sha256 = handroll::sha256_hex(&updated_manifest);
    write_metadata(&dup_manifest, &meta)?;
    assert!(
        verify_snapshot(&dup_manifest, &VerifyOptions::default())
            .err()
            .is_some_and(|msg| msg.contains("duplicate path in manifest.jsonl"))
    );

    // Duplicate ID in results.jsonl
    let dup_results = temp.path().join("dup-results");
    capture_fixture(&dup_results, case_path)?;
    let results_bytes =
        fs::read(dup_results.join(RESULTS_FILE)).map_err(|error| error.to_string())?;
    let mut rows: Vec<BaselineResultRow> = parse_jsonl(&results_bytes, RESULTS_FILE)?;
    let first_row = rows
        .first()
        .cloned()
        .ok_or_else(|| "missing result row".to_owned())?;
    rows.push(first_row);
    let updated_results = serialize_jsonl(&rows, "result row")?;
    fs::write(dup_results.join(RESULTS_FILE), &updated_results)
        .map_err(|error| error.to_string())?;
    let mut meta = read_metadata(&dup_results)?;
    meta.results_sha256 = handroll::sha256_hex(&updated_results);
    write_metadata(&dup_results, &meta)?;
    assert!(
        verify_snapshot(&dup_results, &VerifyOptions::default())
            .err()
            .is_some_and(|msg| msg.contains("duplicate path in results.jsonl"))
    );

    Ok(())
}

#[test]
fn verify_fails_closed_on_incomplete_formatter_and_mixed_config() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let dir = temp.path().join("baseline");
    capture_fixture(&dir, "corpus/reference/case/sections/program-and-tests.fab")?;
    let original = read_metadata(&dir)?;

    // Incomplete snapshot fails both online and offline
    let mut incomplete = original.clone();
    incomplete.complete = false;
    write_metadata(&dir, &incomplete)?;
    assert!(verify_snapshot(&dir, &VerifyOptions::default()).is_err());
    assert!(
        verify_snapshot(
            &dir,
            &VerifyOptions {
                offline: true,
                ..VerifyOptions::default()
            }
        )
        .is_err()
    );

    // Altered formatter_binary_sha256 fails online
    let mut bad_fmt = original.clone();
    bad_fmt.formatter_binary_sha256 = "f".repeat(64);
    write_metadata(&dir, &bad_fmt)?;
    assert!(
        verify_snapshot(&dir, &VerifyOptions::default())
            .err()
            .is_some_and(|msg| msg.contains("formatter_binary_sha256 mismatch"))
    );

    // Altered locale_content_sha256 fails online
    let mut bad_locale = original.clone();
    bad_locale.locale_content_sha256 = "1".repeat(64);
    write_metadata(&dir, &bad_locale)?;
    assert!(
        verify_snapshot(&dir, &VerifyOptions::default())
            .err()
            .is_some_and(|msg| msg.contains("locale_content_sha256 mismatch"))
    );

    // Altered cargo_features fails online
    let mut bad_features = original.clone();
    bad_features
        .cargo_features
        .push("unexpected-feature".to_owned());
    write_metadata(&dir, &bad_features)?;
    assert!(
        verify_snapshot(&dir, &VerifyOptions::default())
            .err()
            .is_some_and(|msg| msg.contains("cargo_features mismatch"))
    );

    // Altered options fails online
    let mut bad_opts = original.clone();
    bad_opts.options.width = Some(80);
    write_metadata(&dir, &bad_opts)?;
    assert!(
        verify_snapshot(&dir, &VerifyOptions::default())
            .err()
            .is_some_and(|msg| msg.contains("snapshot options mismatch"))
    );

    // Restore original metadata and confirm explicit override check also rejects drift
    write_metadata(&dir, &original)?;
    let override_opts = VerifyOptions {
        expected_options: Some(SnapshotOptions {
            translate: true,
            ..SnapshotOptions::canonical_default()
        }),
        ..VerifyOptions::default()
    };
    assert!(verify_snapshot(&dir, &override_opts).is_err());

    Ok(())
}

#[test]
fn eligibility_distinguishes_green_from_diagnostic_only_red() {
    let clean_recon = ReconciliationReport {
        schema: 1,
        suite: "corpus/reference".to_owned(),
        case_filter: None,
        filesystem_fab_count: 2,
        discovered_case_count: 2,
        inventoried_count: 2,
        counts_by_locale: BTreeMap::from([("en".to_owned(), 2)]),
        with_test_section_count: 0,
        test_only_count: 0,
        discrepancies: Vec::new(),
    };
    let green_counts =
        BTreeMap::from([("emitted".to_owned(), 1), ("expected_reject".to_owned(), 1)]);
    let (elig, blockers) = compute_eligibility(false, None, &clean_recon, &green_counts);
    assert_eq!(elig, BaselineEligibility::EligibleGreen);
    assert!(blockers.is_empty());

    let mut dirty_recon = clean_recon.clone();
    dirty_recon.discrepancies.push(InventoryDiscrepancy {
        kind: "filesystem_only".to_owned(),
        path: "corpus/reference/extra.fab".to_owned(),
        detail: "missing from discovery".to_owned(),
    });
    let red_counts = BTreeMap::from([
        ("emitted".to_owned(), 1),
        ("unexpected_reject".to_owned(), 2),
        ("infrastructure_failure".to_owned(), 1),
    ]);
    let (red_elig, red_blockers) = compute_eligibility(
        true,
        Some("corpus/reference/case/sections/program-and-tests.fab"),
        &dirty_recon,
        &red_counts,
    );
    assert_eq!(red_elig, BaselineEligibility::DiagnosticOnlyRed);
    assert!(red_blockers.iter().any(|b| b == "dirty working tree"));
    assert!(red_blockers.iter().any(|b| b == "partial --case filter"));
    assert!(
        red_blockers
            .iter()
            .any(|b| b.contains("reconciliation discrepancy"))
    );
    assert!(
        red_blockers
            .iter()
            .any(|b| b == "2 unexpected_reject case(s)")
    );
    assert!(
        red_blockers
            .iter()
            .any(|b| b == "1 infrastructure_failure case(s)")
    );
}

#[test]
fn scrub_reason_paths_replaces_absolute_case_and_repo_prefixes() {
    let repo_root = Path::new("/tmp/fake-repo");
    let case_abs = Path::new("/tmp/fake-repo/corpus/reference/case/a.fab");
    let rel = "corpus/reference/case/a.fab";
    let raw = format!(
        "cannot reconstruct {}: sibling /tmp/fake-repo/corpus/reference/case/b.fab failed under /tmp/fake-repo",
        case_abs.display()
    );
    let scrubbed = scrub_reason_paths(raw, case_abs, Some(repo_root), rel);
    assert_eq!(
        scrubbed,
        "cannot reconstruct corpus/reference/case/a.fab: sibling corpus/reference/case/b.fab failed under ."
    );
    assert!(!scrubbed.contains("/tmp/fake-repo"));
}

#[test]
fn shard_capture_matches_sequential_in_process_rows_and_blobs() -> Result<(), String> {
    let temp = tempfile::tempdir().map_err(|error| error.to_string())?;
    let root = repo_root()
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let suite = root.join("corpus/reference");
    let cases_root = resolve_cases_root(&suite)?;
    let lib_home = root.join("native");

    let mut entries = Vec::new();
    for rel in [
        "corpus/reference/case/sections/program-and-tests.fab",
        "corpus/reference/case/sections/latin-sections.fab",
        "corpus/reference/reject/pilcrow/format-type-unsupported-reject.fab",
    ] {
        let inv = run_inventory(&suite, Some(Path::new(rel)))?;
        entries.extend(inv.entries);
    }
    entries.sort_by(|left, right| left.path.cmp(&right.path));

    let (mut seq_rows, seq_blobs, _) =
        capture_rows_in_process(&entries, &root, &cases_root, &lib_home)?;
    seq_rows.sort_by(|left, right| left.path.cmp(&right.path));

    let manifest_bytes = serialize_jsonl(&entries, "manifest row")?;
    let manifest_path = temp.path().join(MANIFEST_FILE);
    fs::write(&manifest_path, &manifest_bytes).map_err(|error| error.to_string())?;

    let mut merged_rows = Vec::new();
    let mut merged_blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for shard_index in 0..2usize {
        let shard_dir = temp.path().join(format!("shard-{shard_index}"));
        run_baseline_shard(&BaselineShardOptions {
            suite: suite.clone(),
            manifest: manifest_path.clone(),
            out_dir: shard_dir.clone(),
            shard_index,
            shard_count: 2,
            library_home: Some(lib_home.clone()),
        })?;
        let rows_bytes =
            fs::read(shard_dir.join("rows.jsonl")).map_err(|error| error.to_string())?;
        let shard_rows: Vec<BaselineResultRow> = parse_jsonl(&rows_bytes, "rows.jsonl")?;
        for row in shard_rows {
            for blob_ref in [
                row.raw_program.as_ref(),
                row.raw_test.as_ref(),
                row.reconstructed.as_ref(),
                row.canonical.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                let bytes =
                    fs::read(shard_dir.join(&blob_ref.blob)).map_err(|error| error.to_string())?;
                merged_blobs.entry(blob_ref.blob.clone()).or_insert(bytes);
            }
            merged_rows.push(row);
        }
    }
    merged_rows.sort_by(|left, right| left.path.cmp(&right.path));

    assert_eq!(
        serialize_jsonl(&seq_rows, "seq")?,
        serialize_jsonl(&merged_rows, "merged")?
    );
    assert_eq!(seq_blobs, merged_blobs);
    Ok(())
}
