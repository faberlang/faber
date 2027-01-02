//! Integrity verification, outcome re-derivation, completeness checks, and byte-level replay
//! comparison for persisted native-frontend roundtrip snapshots.

use super::{
    BaselineResultRow, IN_PROCESS_FORMATTER_MODE, MANIFEST_FILE, RESULTS_FILE, SNAPSHOT_FILE,
    SNAPSHOT_SCHEMA_VERSION, SnapshotMetadata, SnapshotOptions, VerifyOptions, VerifyReport,
    absolutize_path, active_cargo_features, compute_canonical_corpus_sha256, compute_eligibility,
    compute_row_counts, hash_directory_tree, parse_jsonl, read_bootstrap_pin, sha256_file,
};
use crate::native_roundtrip::inventory::{INVENTORY_SCHEMA_VERSION, InventoryEntry};
use crate::native_roundtrip::normalize::{BlobRef, SectionEmitFlags, verify_blob_ref};
use crate::native_roundtrip::outcome::{
    NormalizationOutcomeInput, NormalizationStatus, OUTCOME_SCHEMA_VERSION, OutcomeKind,
    judge_case_outcome,
};
use crate::native_roundtrip::reference::{
    REFERENCE_SCHEMA_VERSION, ReferenceEntry, ReferenceStage, ReferenceStatus, find_repo_root,
    is_sha256_hex, resolve_library_home,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// Verify internal integrity, row invariants, re-derived outcomes, blob hashes, recomputed
/// aggregates, completeness, and (unless `options.offline`) live runner/formatter/environment
/// consistency for a snapshot directory.
///
/// # Errors
///
/// Fails closed on any missing file, incomplete snapshot, invalid JSON/JSONL, schema mismatch,
/// hash mismatch, expected-manifest mismatch, duplicate/unsorted/misaligned row,
/// missing/corrupted blob, row invariant or outcome re-derivation violation, aggregate or
/// completeness mismatch, eligibility mismatch, formatter identity mismatch, or live
/// configuration mismatch.
pub fn verify_snapshot(
    baseline_dir: &Path,
    options: &VerifyOptions,
) -> Result<VerifyReport, String> {
    if !baseline_dir.is_dir() {
        return Err(format!(
            "baseline path is not a directory: {}",
            baseline_dir.display()
        ));
    }

    let snapshot_path = baseline_dir.join(SNAPSHOT_FILE);
    let snapshot_bytes = fs::read(&snapshot_path)
        .map_err(|error| format!("cannot read {}: {error}", snapshot_path.display()))?;
    let metadata: SnapshotMetadata = serde_json::from_slice(&snapshot_bytes)
        .map_err(|error| format!("invalid JSON in {}: {error}", snapshot_path.display()))?;
    if metadata.schema != SNAPSHOT_SCHEMA_VERSION {
        return Err(format!(
            "snapshot schema mismatch: got {}, expected {SNAPSHOT_SCHEMA_VERSION}",
            metadata.schema
        ));
    }
    if !metadata.complete {
        return Err("snapshot is incomplete (complete=false)".to_owned());
    }

    let manifest_path = baseline_dir.join(MANIFEST_FILE);
    let manifest_bytes = fs::read(&manifest_path)
        .map_err(|error| format!("cannot read {}: {error}", manifest_path.display()))?;
    let actual_manifest_sha = handroll::sha256_hex(&manifest_bytes);
    if actual_manifest_sha != metadata.manifest_sha256 {
        return Err(format!(
            "manifest.jsonl sha256 mismatch: actual {actual_manifest_sha} != recorded {}",
            metadata.manifest_sha256
        ));
    }
    if let Some(expected_manifest) = options.expected_manifest_sha256.as_deref()
        && actual_manifest_sha != expected_manifest
    {
        return Err(format!(
            "manifest.jsonl sha256 mismatch vs expected manifest: actual {actual_manifest_sha} != expected {expected_manifest}"
        ));
    }

    let results_path = baseline_dir.join(RESULTS_FILE);
    let results_bytes = fs::read(&results_path)
        .map_err(|error| format!("cannot read {}: {error}", results_path.display()))?;
    let actual_results_sha = handroll::sha256_hex(&results_bytes);
    if actual_results_sha != metadata.results_sha256 {
        return Err(format!(
            "results.jsonl sha256 mismatch: actual {actual_results_sha} != recorded {}",
            metadata.results_sha256
        ));
    }

    let manifest_rows: Vec<InventoryEntry> = parse_jsonl(&manifest_bytes, MANIFEST_FILE)?;
    let result_rows: Vec<BaselineResultRow> = parse_jsonl(&results_bytes, RESULTS_FILE)?;

    verify_manifest_rows(&manifest_rows)?;
    verify_result_rows(&result_rows)?;

    if manifest_rows.len() != result_rows.len() {
        return Err(format!(
            "manifest/results row count mismatch: manifest={} results={}",
            manifest_rows.len(),
            result_rows.len()
        ));
    }

    let mut verified_blobs = BTreeSet::new();
    for (inv, row) in manifest_rows.iter().zip(result_rows.iter()) {
        verify_row_alignment_and_invariants(inv, row, baseline_dir, &mut verified_blobs)?;
    }

    verify_snapshot_aggregates(&metadata, &manifest_rows, &result_rows)?;

    if !options.offline {
        verify_live_environment(baseline_dir, &metadata, options)?;
    }

    Ok(VerifyReport {
        baseline_dir: baseline_dir.to_path_buf(),
        case_count: result_rows.len(),
        blob_count: verified_blobs.len(),
        offline: options.offline,
        metadata,
    })
}

/// Verify both snapshots independently (offline internal integrity) and assert byte-for-byte
/// equality of `manifest.jsonl`, `results.jsonl`, `snapshot.json`, and every referenced blob.
///
/// Excludes volatile `run_meta.json`.
///
/// # Errors
///
/// Returns an error if either snapshot fails verification or any compared file or blob differs.
pub fn compare_snapshots(dir_a: &Path, dir_b: &Path) -> Result<(), String> {
    let offline = VerifyOptions {
        offline: true,
        ..VerifyOptions::default()
    };
    verify_snapshot(dir_a, &offline)
        .map_err(|error| format!("snapshot A ({}) invalid: {error}", dir_a.display()))?;
    verify_snapshot(dir_b, &offline)
        .map_err(|error| format!("snapshot B ({}) invalid: {error}", dir_b.display()))?;

    for filename in [MANIFEST_FILE, RESULTS_FILE, SNAPSHOT_FILE] {
        let bytes_a = fs::read(dir_a.join(filename))
            .map_err(|error| format!("cannot read {}/{filename}: {error}", dir_a.display()))?;
        let bytes_b = fs::read(dir_b.join(filename))
            .map_err(|error| format!("cannot read {}/{filename}: {error}", dir_b.display()))?;
        if bytes_a != bytes_b {
            return Err(format!(
                "{filename} differs between {} and {}",
                dir_a.display(),
                dir_b.display()
            ));
        }
    }

    let results_bytes = fs::read(dir_a.join(RESULTS_FILE))
        .map_err(|error| format!("cannot read {RESULTS_FILE}: {error}"))?;
    let rows: Vec<BaselineResultRow> = parse_jsonl(&results_bytes, RESULTS_FILE)?;
    let mut blob_paths = BTreeSet::new();
    for row in &rows {
        for blob in present_blobs(row) {
            blob_paths.insert(blob.blob.as_str());
        }
    }

    for rel in blob_paths {
        let bytes_a = fs::read(dir_a.join(rel))
            .map_err(|error| format!("cannot read {}/{rel}: {error}", dir_a.display()))?;
        let bytes_b = fs::read(dir_b.join(rel))
            .map_err(|error| format!("cannot read {}/{rel}: {error}", dir_b.display()))?;
        if bytes_a != bytes_b {
            return Err(format!(
                "blob {rel} differs between {} and {}",
                dir_a.display(),
                dir_b.display()
            ));
        }
    }

    Ok(())
}

fn verify_manifest_rows(rows: &[InventoryEntry]) -> Result<(), String> {
    let mut prev_path: Option<&str> = None;
    let mut seen_paths = BTreeSet::new();
    let mut seen_case_ids = BTreeSet::new();
    for entry in rows {
        if entry.schema != INVENTORY_SCHEMA_VERSION {
            return Err(format!(
                "manifest {}: schema mismatch {} (expected {INVENTORY_SCHEMA_VERSION})",
                entry.path, entry.schema
            ));
        }
        if !seen_paths.insert(entry.path.as_str()) {
            return Err(format!("duplicate path in {MANIFEST_FILE}: {}", entry.path));
        }
        if !seen_case_ids.insert(entry.case_id.as_str()) {
            return Err(format!(
                "duplicate case_id in {MANIFEST_FILE}: {}",
                entry.case_id
            ));
        }
        if let Some(previous) = prev_path
            && entry.path.as_str() <= previous
        {
            return Err(format!(
                "{MANIFEST_FILE} is not strictly sorted: '{}' after '{previous}'",
                entry.path
            ));
        }
        prev_path = Some(entry.path.as_str());
    }
    Ok(())
}

fn verify_result_rows(rows: &[BaselineResultRow]) -> Result<(), String> {
    let mut prev_path: Option<&str> = None;
    let mut seen_paths = BTreeSet::new();
    let mut seen_case_ids = BTreeSet::new();
    for row in rows {
        if row.schema != SNAPSHOT_SCHEMA_VERSION {
            return Err(format!(
                "result {}: schema mismatch {} (expected {SNAPSHOT_SCHEMA_VERSION})",
                row.path, row.schema
            ));
        }
        if row.judged.schema != OUTCOME_SCHEMA_VERSION {
            return Err(format!(
                "result {}: judged schema mismatch {} (expected {OUTCOME_SCHEMA_VERSION})",
                row.path, row.judged.schema
            ));
        }
        if !seen_paths.insert(row.path.as_str()) {
            return Err(format!("duplicate path in {RESULTS_FILE}: {}", row.path));
        }
        if !seen_case_ids.insert(row.case_id.as_str()) {
            return Err(format!(
                "duplicate case_id in {RESULTS_FILE}: {}",
                row.case_id
            ));
        }
        if let Some(previous) = prev_path
            && row.path.as_str() <= previous
        {
            return Err(format!(
                "{RESULTS_FILE} is not strictly sorted: '{}' after '{previous}'",
                row.path
            ));
        }
        prev_path = Some(row.path.as_str());
    }
    Ok(())
}

fn verify_row_alignment_and_invariants(
    inv: &InventoryEntry,
    row: &BaselineResultRow,
    baseline_dir: &Path,
    verified_blobs: &mut BTreeSet<String>,
) -> Result<(), String> {
    if inv.path != row.path
        || inv.case_id != row.case_id
        || inv.input_sha256 != row.input_sha256
        || inv.locale != row.locale
        || inv.has_program != row.has_program
        || inv.has_test_section != row.has_test_section
        || inv.test_only != row.test_only
    {
        return Err(format!(
            "manifest/result mismatch at manifest='{}' result='{}'",
            inv.path, row.path
        ));
    }
    if row.judged.path != row.path
        || row.judged.case_id != row.case_id
        || row.judged.input_sha256 != row.input_sha256
        || row.judged.locale != row.locale
    {
        return Err(format!("{}: judged outcome identity mismatch", row.path));
    }

    for (label, blob_ref) in named_present_blobs(row) {
        verify_blob_ref(&row.path, label, blob_ref, baseline_dir)?;
        verified_blobs.insert(blob_ref.blob.clone());
    }

    verify_outcome_artifact_invariants(row)?;
    verify_judged_outcome(inv, row)?;
    Ok(())
}

fn verify_outcome_artifact_invariants(row: &BaselineResultRow) -> Result<(), String> {
    if !row.has_program
        && (row.raw_program.is_some()
            || row.program_flags.is_some()
            || row.canonical_program_reemitted)
    {
        return Err(format!(
            "{}: non-program row must not carry program artifacts or flags",
            row.path
        ));
    }
    if !row.has_test_section
        && (row.raw_test.is_some() || row.test_flags.is_some() || row.canonical_test_reemitted)
    {
        return Err(format!(
            "{}: non-test row must not carry test artifacts or flags",
            row.path
        ));
    }

    match row.judged.outcome {
        OutcomeKind::Emitted => {
            if row.judged.normalization_status != Some(NormalizationStatus::Succeeded) {
                return Err(format!(
                    "{}: emitted row must have normalization_status=succeeded",
                    row.path
                ));
            }
            if !row.judged.source_errors.is_empty()
                || !row.judged.post_source_errors.is_empty()
                || !row.judged.normalization_errors.is_empty()
            {
                return Err(format!(
                    "{}: emitted row must not contain error diagnostics",
                    row.path
                ));
            }
            if row.has_program {
                let flags = row.program_flags.ok_or_else(|| {
                    format!("{}: emitted program row missing program_flags", row.path)
                })?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: emitted program row has incomplete program_flags",
                        row.path
                    ));
                }
                if row.raw_program.is_none() || !row.canonical_program_reemitted {
                    return Err(format!(
                        "{}: emitted program row missing raw_program or canonical_program_reemitted",
                        row.path
                    ));
                }
            }
            if row.has_test_section {
                let flags = row
                    .test_flags
                    .ok_or_else(|| format!("{}: emitted test row missing test_flags", row.path))?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: emitted test row has incomplete test_flags",
                        row.path
                    ));
                }
                if row.raw_test.is_none() || !row.canonical_test_reemitted {
                    return Err(format!(
                        "{}: emitted test row missing raw_test or canonical_test_reemitted",
                        row.path
                    ));
                }
            }
            if row.reconstructed.is_none() || row.canonical.is_none() {
                return Err(format!(
                    "{}: emitted row missing reconstructed or canonical blob",
                    row.path
                ));
            }
        }
        OutcomeKind::UnexpectedAccept => {}
        OutcomeKind::ExpectedReject
        | OutcomeKind::UnexpectedReject
        | OutcomeKind::CapabilityRefusal
        | OutcomeKind::MissingContext
        | OutcomeKind::UnsupportedDocument
        | OutcomeKind::InfrastructureFailure => {
            if row.canonical.is_some()
                || row.canonical_program_reemitted
                || row.canonical_test_reemitted
            {
                return Err(format!(
                    "{}: {} row must not carry canonical blob or reemitted flags",
                    row.path,
                    row.judged.outcome.as_str()
                ));
            }
        }
    }

    Ok(())
}

fn verify_judged_outcome(inv: &InventoryEntry, row: &BaselineResultRow) -> Result<(), String> {
    if row.judged.normalization_status.is_none() && !row.judged.normalization_diagnostics.is_empty()
    {
        return Err(format!(
            "{}: normalization_diagnostics present without normalization_status",
            row.path
        ));
    }

    match row.judged.reference_status {
        ReferenceStatus::Emitted => {
            if row.test_only || row.judged.reference_stage != ReferenceStage::Complete {
                return Err(format!(
                    "{}: emitted reference row must be non-test-only at stage complete",
                    row.path
                ));
            }
            if row.raw_program.is_none()
                || !row.program_flags.is_some_and(SectionEmitFlags::all_passed)
            {
                return Err(format!(
                    "{}: emitted reference row missing raw_program or passing program_flags",
                    row.path
                ));
            }
        }
        ReferenceStatus::TestOnlyDeferred => {
            if !row.test_only || row.judged.reference_stage != ReferenceStage::TestOnly {
                return Err(format!(
                    "{}: test_only_deferred reference row must be test-only at stage test_only",
                    row.path
                ));
            }
            if row.raw_program.is_some() || row.program_flags.is_some() {
                return Err(format!(
                    "{}: test_only_deferred reference row must not carry program artifacts",
                    row.path
                ));
            }
        }
        ReferenceStatus::Failed => {
            if row.raw_program.is_some()
                || row.canonical.is_some()
                || row.canonical_program_reemitted
                || row.canonical_test_reemitted
            {
                return Err(format!(
                    "{}: failed reference row must not carry raw_program or canonical artifacts",
                    row.path
                ));
            }
        }
    }

    let flags = row.program_flags.unwrap_or(SectionEmitFlags::NONE);
    let reconstructed_ref = ReferenceEntry {
        schema: REFERENCE_SCHEMA_VERSION,
        path: inv.path.clone(),
        case_id: inv.case_id.clone(),
        input_sha256: inv.input_sha256.clone(),
        locale: inv.locale.clone(),
        has_program: inv.has_program,
        has_test_section: inv.has_test_section,
        test_only: inv.test_only,
        status: row.judged.reference_status,
        stage: row.judged.reference_stage,
        analysis_ran: flags.analysis_ran,
        generator_invoked: flags.generator_invoked,
        generator_substituted: false,
        reanalysis_ran: flags.reanalysis_ran,
        reanalysis_passed: flags.reanalysis_passed,
        source_body_sha256: None,
        raw_program_sha256: row.raw_program.as_ref().map(|blob| blob.sha256.clone()),
        raw_program_bytes: row.raw_program.as_ref().map(|blob| blob.bytes),
        raw_program_blob: row.raw_program.as_ref().map(|blob| blob.blob.clone()),
        body_changed_from_source: None,
        source_diagnostics: row.judged.source_diagnostics.clone(),
        post_source_diagnostics: row.judged.post_source_diagnostics.clone(),
        reanalysis_diagnostics: Vec::new(),
    };
    let reconstructed_norm =
        row.judged
            .normalization_status
            .map(|status| NormalizationOutcomeInput {
                status,
                stage: String::new(),
                reason: None,
                diagnostics: row.judged.normalization_diagnostics.clone(),
            });
    let rederived = judge_case_outcome(inv, &reconstructed_ref, reconstructed_norm.as_ref());

    if rederived.outcome != row.judged.outcome {
        return Err(format!(
            "{}: judged outcome mismatch: recorded={} rederived={}",
            row.path,
            row.judged.outcome.as_str(),
            rederived.outcome.as_str()
        ));
    }
    if rederived.expected_reject_tokens != row.judged.expected_reject_tokens {
        return Err(format!(
            "{}: expected_reject_tokens mismatch on re-derivation",
            row.path
        ));
    }
    if rederived.reject_checks != row.judged.reject_checks {
        return Err(format!(
            "{}: reject_checks mismatch on re-derivation",
            row.path
        ));
    }
    if rederived.source_errors != row.judged.source_errors {
        return Err(format!(
            "{}: source_errors mismatch on re-derivation",
            row.path
        ));
    }
    if rederived.post_source_errors != row.judged.post_source_errors {
        return Err(format!(
            "{}: post_source_errors mismatch on re-derivation",
            row.path
        ));
    }
    if rederived.normalization_errors != row.judged.normalization_errors {
        return Err(format!(
            "{}: normalization_errors mismatch on re-derivation",
            row.path
        ));
    }
    if rederived.warnings != row.judged.warnings {
        return Err(format!("{}: warnings mismatch on re-derivation", row.path));
    }
    if rederived.refusal_class != row.judged.refusal_class {
        return Err(format!(
            "{}: refusal_class mismatch on re-derivation",
            row.path
        ));
    }
    if rederived.bound_target != row.judged.bound_target {
        return Err(format!(
            "{}: bound_target mismatch on re-derivation",
            row.path
        ));
    }
    if rederived.ignored_target_overrides != row.judged.ignored_target_overrides {
        return Err(format!(
            "{}: ignored_target_overrides mismatch on re-derivation",
            row.path
        ));
    }
    Ok(())
}

fn verify_snapshot_aggregates(
    metadata: &SnapshotMetadata,
    manifest_rows: &[InventoryEntry],
    result_rows: &[BaselineResultRow],
) -> Result<(), String> {
    if metadata.suite != metadata.reconciliation.suite {
        return Err(format!(
            "snapshot suite '{}' != reconciliation.suite '{}'",
            metadata.suite, metadata.reconciliation.suite
        ));
    }
    if metadata.case_filter != metadata.reconciliation.case_filter {
        return Err(format!(
            "snapshot case_filter {:?} != reconciliation.case_filter {:?}",
            metadata.case_filter, metadata.reconciliation.case_filter
        ));
    }

    let mut manifest_counts_by_locale = BTreeMap::new();
    let mut manifest_with_test_section_count = 0usize;
    let mut manifest_test_only_count = 0usize;
    for entry in manifest_rows {
        *manifest_counts_by_locale
            .entry(entry.locale.clone())
            .or_insert(0) += 1;
        if entry.has_test_section {
            manifest_with_test_section_count += 1;
        }
        if entry.test_only {
            manifest_test_only_count += 1;
        }
    }

    let (counts_by_outcome, counts_by_locale, counts_by_stage) = compute_row_counts(result_rows);
    if counts_by_outcome != metadata.counts_by_outcome {
        return Err("snapshot counts_by_outcome mismatch against results.jsonl".to_owned());
    }
    if counts_by_locale != metadata.counts_by_locale {
        return Err("snapshot counts_by_locale mismatch against results.jsonl".to_owned());
    }
    if counts_by_stage != metadata.counts_by_stage {
        return Err("snapshot counts_by_stage mismatch against results.jsonl".to_owned());
    }
    let canonical_corpus_sha256 = compute_canonical_corpus_sha256(result_rows);
    if canonical_corpus_sha256 != metadata.canonical_corpus_sha256 {
        return Err(format!(
            "snapshot canonical_corpus_sha256 mismatch: actual {canonical_corpus_sha256} != recorded {}",
            metadata.canonical_corpus_sha256
        ));
    }
    if metadata.reconciliation.inventoried_count != manifest_rows.len() {
        return Err(format!(
            "snapshot reconciliation.inventoried_count {} != manifest length {}",
            metadata.reconciliation.inventoried_count,
            manifest_rows.len()
        ));
    }
    if metadata.reconciliation.counts_by_locale != manifest_counts_by_locale {
        return Err(
            "snapshot reconciliation.counts_by_locale mismatch against manifest.jsonl".to_owned(),
        );
    }
    if metadata.reconciliation.with_test_section_count != manifest_with_test_section_count {
        return Err(format!(
            "snapshot reconciliation.with_test_section_count {} != manifest count {manifest_with_test_section_count}",
            metadata.reconciliation.with_test_section_count
        ));
    }
    if metadata.reconciliation.test_only_count != manifest_test_only_count {
        return Err(format!(
            "snapshot reconciliation.test_only_count {} != manifest count {manifest_test_only_count}",
            metadata.reconciliation.test_only_count
        ));
    }
    if metadata.reconciliation.discovered_case_count < metadata.reconciliation.inventoried_count {
        return Err(format!(
            "snapshot reconciliation.discovered_case_count {} < inventoried_count {}",
            metadata.reconciliation.discovered_case_count,
            metadata.reconciliation.inventoried_count
        ));
    }
    if metadata.reconciliation.filesystem_fab_count < metadata.reconciliation.inventoried_count {
        return Err(format!(
            "snapshot reconciliation.filesystem_fab_count {} < inventoried_count {}",
            metadata.reconciliation.filesystem_fab_count, metadata.reconciliation.inventoried_count
        ));
    }
    if metadata.case_filter.is_none()
        && (metadata.reconciliation.inventoried_count
            != metadata.reconciliation.discovered_case_count
            || metadata.reconciliation.inventoried_count
                != metadata.reconciliation.filesystem_fab_count)
    {
        return Err(format!(
            "unfiltered snapshot inventory is incomplete: inventoried={} discovered={} filesystem={}",
            metadata.reconciliation.inventoried_count,
            metadata.reconciliation.discovered_case_count,
            metadata.reconciliation.filesystem_fab_count
        ));
    }

    let (expected_eligibility, expected_blockers) = compute_eligibility(
        metadata.git_dirty,
        metadata.case_filter.as_deref(),
        &metadata.reconciliation,
        manifest_rows.len(),
        result_rows.len(),
        &counts_by_outcome,
    );
    if metadata.eligibility != expected_eligibility
        || metadata.eligibility_blockers != expected_blockers
    {
        return Err(format!(
            "snapshot eligibility mismatch: recorded=({:?}, {:?}) expected=({:?}, {:?})",
            metadata.eligibility,
            metadata.eligibility_blockers,
            expected_eligibility,
            expected_blockers
        ));
    }

    if !is_sha256_hex(&metadata.runner_binary_sha256)
        || !is_sha256_hex(&metadata.formatter_binary_sha256)
        || !is_sha256_hex(&metadata.bootstrap_pin_sha256)
        || !is_sha256_hex(&metadata.locale_content_sha256)
        || !is_sha256_hex(&metadata.library_content_sha256)
    {
        return Err("snapshot metadata contains malformed SHA-256 digest".to_owned());
    }

    if metadata.options.formatter_mode == IN_PROCESS_FORMATTER_MODE
        && metadata.formatter_binary_sha256 != metadata.runner_binary_sha256
    {
        return Err(format!(
            "formatter_binary_sha256 mismatch: in-process formatter digest {} != runner_binary_sha256 {}",
            metadata.formatter_binary_sha256, metadata.runner_binary_sha256
        ));
    }

    Ok(())
}

fn verify_live_environment(
    baseline_dir: &Path,
    metadata: &SnapshotMetadata,
    options: &VerifyOptions,
) -> Result<(), String> {
    let expected_runner = match options.expected_runner_binary_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let exe = std::env::current_exe()
                .map_err(|error| format!("cannot resolve current runner executable: {error}"))?;
            sha256_file(&exe)?
        }
    };
    if metadata.runner_binary_sha256 != expected_runner {
        return Err(format!(
            "runner_binary_sha256 mismatch: snapshot={} live={expected_runner}",
            metadata.runner_binary_sha256
        ));
    }

    let expected_formatter = options
        .expected_formatter_binary_sha256
        .clone()
        .unwrap_or(expected_runner);
    if metadata.formatter_binary_sha256 != expected_formatter {
        return Err(format!(
            "formatter_binary_sha256 mismatch: snapshot={} live={expected_formatter}",
            metadata.formatter_binary_sha256
        ));
    }

    let expected_features = options
        .expected_cargo_features
        .clone()
        .unwrap_or_else(active_cargo_features);
    if metadata.cargo_features != expected_features {
        return Err(format!(
            "cargo_features mismatch: snapshot={:?} live={expected_features:?}",
            metadata.cargo_features
        ));
    }

    let expected_options = options
        .expected_options
        .clone()
        .unwrap_or_else(SnapshotOptions::canonical_default);
    if metadata.options != expected_options {
        return Err(format!(
            "snapshot options mismatch: snapshot={:?} live={expected_options:?}",
            metadata.options
        ));
    }

    let needs_repo_root = options.expected_bootstrap_pin_sha256.is_none()
        || options.expected_locale_content_sha256.is_none()
        || (options.expected_library_content_sha256.is_none() && options.library_home.is_none());
    let repo_root = if needs_repo_root {
        let abs_dir = absolutize_path(baseline_dir)?;
        find_repo_root(&abs_dir).or_else(|| {
            std::env::current_dir()
                .ok()
                .and_then(|cwd| find_repo_root(&cwd))
        })
    } else {
        None
    };

    let expected_bootstrap = match options.expected_bootstrap_pin_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let root = repo_root.as_deref().ok_or_else(|| {
                "cannot locate repository root for live bootstrap.toml check; pass --offline"
                    .to_owned()
            })?;
            read_bootstrap_pin(root)?.0
        }
    };
    if metadata.bootstrap_pin_sha256 != expected_bootstrap {
        return Err(format!(
            "bootstrap_pin_sha256 mismatch: snapshot={} live={expected_bootstrap}",
            metadata.bootstrap_pin_sha256
        ));
    }

    let expected_locale = match options.expected_locale_content_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let root = repo_root.as_deref().ok_or_else(|| {
                "cannot locate repository root for live locale/ check; pass --offline".to_owned()
            })?;
            hash_directory_tree(&root.join("locale"))?
        }
    };
    if metadata.locale_content_sha256 != expected_locale {
        return Err(format!(
            "locale_content_sha256 mismatch: snapshot={} live={expected_locale}",
            metadata.locale_content_sha256
        ));
    }

    let expected_library = match options.expected_library_content_sha256.as_deref() {
        Some(value) => value.to_owned(),
        None => {
            let lib_abs =
                resolve_library_home(repo_root.as_deref(), options.library_home.as_deref())?;
            hash_directory_tree(&lib_abs)?
        }
    };
    if metadata.library_content_sha256 != expected_library {
        return Err(format!(
            "library_content_sha256 mismatch: snapshot={} live={expected_library}",
            metadata.library_content_sha256
        ));
    }

    Ok(())
}

fn named_present_blobs(row: &BaselineResultRow) -> Vec<(&'static str, &BlobRef)> {
    let mut out = Vec::new();
    if let Some(blob) = row.raw_program.as_ref() {
        out.push(("raw_program", blob));
    }
    if let Some(blob) = row.raw_test.as_ref() {
        out.push(("raw_test", blob));
    }
    if let Some(blob) = row.reconstructed.as_ref() {
        out.push(("reconstructed", blob));
    }
    if let Some(blob) = row.canonical.as_ref() {
        out.push(("canonical", blob));
    }
    out
}

fn present_blobs(row: &BaselineResultRow) -> Vec<&BlobRef> {
    let mut out = Vec::new();
    if let Some(blob) = row.raw_program.as_ref() {
        out.push(blob);
    }
    if let Some(blob) = row.raw_test.as_ref() {
        out.push(blob);
    }
    if let Some(blob) = row.reconstructed.as_ref() {
        out.push(blob);
    }
    if let Some(blob) = row.canonical.as_ref() {
        out.push(blob);
    }
    out
}
