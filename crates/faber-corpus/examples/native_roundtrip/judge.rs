//! Adapter wiring `native_roundtrip judge --baseline DIR --responses DIR --out DIR` to B1
//! `protocol` and B2 `compare`.

use super::common::{
    detect_repo_root, hash_library_tree, load_verified_baseline, read_verified_blob,
    read_verified_original_source, resolve_cases_root_for_baseline, resolve_library_home_dir,
    response_to_candidate_record, sanitize_case_id_for_dir, sha256_file, write_json_file,
};
use faber_corpus::native_roundtrip::compare::{
    BaselineCaseInput, CandidateRecord, CompareSummary, DiffLimits, InProcessA3Formatter,
    RetainedRawArtifacts, RowComparisonSummary, RowVerdict, RunVerdict, compare_case_set,
};
use faber_corpus::native_roundtrip::protocol::{
    BatchCaseRequest, BatchRequest, OUTPUT_SUBDIR, ProviderInfo, REQUESTS_FILE, RESPONSES_FILE,
    read_batch_requests, read_batch_responses,
};
use faber_corpus::native_roundtrip::reference::RecordedDiagnostic;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

/// Schema version written into `judge_summary.json`.
pub const JUDGE_REPORT_SCHEMA_VERSION: u32 = 1;

/// Filename for the judge aggregate summary inside `--out`.
pub const JUDGE_SUMMARY_FILE: &str = "judge_summary.json";

/// Filename for per-row comparison summaries inside `--out`.
pub const JUDGE_ROWS_FILE: &str = "rows.jsonl";

/// Subdirectory holding retained failure artifacts and bounded diffs inside `--out`.
pub const JUDGE_DIFFS_DIR: &str = "diffs";

/// Arguments for the `judge` CLI subcommand.
#[derive(Debug, Clone)]
pub struct JudgeArgs {
    /// Persisted Phase A baseline snapshot directory.
    pub baseline: PathBuf,
    /// Directory containing `responses.jsonl`, or direct path to a `responses.jsonl` file.
    pub responses: PathBuf,
    /// Output directory where `judge_summary.json`, `rows.jsonl`, and `diffs/` are written.
    pub out: PathBuf,
    /// Optional explicit path to `requests.jsonl` used to validate the responses.
    pub requests: Option<PathBuf>,
    /// Optional explicit corpus `cases_dir` root.
    pub cases_root: Option<PathBuf>,
    /// Optional explicit library home (defaults to `<repo_root>/native`).
    pub library_home: Option<PathBuf>,
    /// Optional repository root for `InProcessA3Formatter::from_current_process`.
    pub repo_root: Option<PathBuf>,
    /// Maximum UTF-8 bytes kept in each bounded diff preview.
    pub diff_max_bytes: usize,
    /// Maximum lines kept in each bounded diff preview.
    pub diff_max_lines: usize,
}

/// Top-level persisted status distinguishing pass, mismatch, blocked, stale, corrupt, and
/// incomplete judge outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JudgeStatus {
    /// Baseline, formatter proof, transport, and every row matched identically.
    Pass,
    /// Transport and baseline passed, but one or more row or set-integrity checks failed.
    Fail,
    /// B2 blocked scoring before any row comparison ran (identity/eligibility/capability).
    BaselineBlocked,
    /// Baseline snapshot itself failed offline integrity verification.
    BaselineCorrupt,
    /// Request/response transport failed due to stale digest or identity mismatch.
    StaleOrIdentityMismatch,
    /// Request/response transport failed due to incomplete write or missing terminal record.
    IncompleteTransport,
    /// Request/response transport failed due to malformed/corrupt/forbidden wire content.
    CorruptTransport,
    /// Required local input, library home, or repository context was missing or invalid.
    InputError,
}

impl JudgeStatus {
    /// Return the stable lowercase string identifier for this judge status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::BaselineBlocked => "baseline_blocked",
            Self::BaselineCorrupt => "baseline_corrupt",
            Self::StaleOrIdentityMismatch => "stale_or_identity_mismatch",
            Self::IncompleteTransport => "incomplete_transport",
            Self::CorruptTransport => "corrupt_transport",
            Self::InputError => "input_error",
        }
    }
}

/// Machine-readable report persisted to `judge_summary.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JudgeReport {
    /// Schema version (`1`).
    pub schema: u32,
    /// Distinct judge status (`pass`, `fail`, `baseline_blocked`, `baseline_corrupt`, etc.).
    pub status: JudgeStatus,
    /// Executable SHA-256 of the judge CLI process running this command.
    pub judge_binary_sha256: Option<String>,
    /// Candidate provider identity reported by the B1 response terminal record, when parsed.
    pub candidate_provider: Option<ProviderInfo>,
    /// Source baseline `manifest_sha256`, when loaded.
    pub manifest_sha256: Option<String>,
    /// Request batch `batch_digest`, when loaded.
    pub batch_digest: Option<String>,
    /// Number of failing rows whose retained raw/reconstructed/canonical diffs were persisted.
    pub retained_failure_count: usize,
    /// Human-readable error detail when status is non-passing.
    pub detail: Option<String>,
    /// Full B2 [`CompareSummary`] when scoring ran or returned `BaselineBlocked`.
    pub compare: Option<CompareSummary>,
}

/// Execute `judge`: verify baseline offline, validate B1 transport strictly, convert B1 records
/// to B2 `CandidateRecord`s, enforce B2 pre-scoring frozen formatter verification, persist summary
/// plus failure diffs, and return `Err` on every non-passing outcome.
///
/// # Errors
///
/// Returns an explicit error for every non-`Pass` status after writing `judge_summary.json`.
pub fn run_judge(args: &JudgeArgs) -> Result<JudgeReport, String> {
    fs::create_dir_all(&args.out).map_err(|error| {
        format!(
            "cannot create judge output directory {}: {error}",
            args.out.display()
        )
    })?;
    let judge_binary_sha256 = std::env::current_exe()
        .ok()
        .and_then(|exe| sha256_file(&exe).ok());

    let loaded = match load_verified_baseline(&args.baseline) {
        Ok(loaded) => loaded,
        Err(detail) => {
            return persist_error_report(
                &args.out,
                JudgeStatus::BaselineCorrupt,
                judge_binary_sha256,
                None,
                None,
                None,
                detail,
            );
        }
    };

    let cases_root = match resolve_cases_root_for_baseline(
        &loaded.metadata,
        &loaded.dir,
        args.cases_root.as_deref(),
        args.repo_root.as_deref(),
    ) {
        Ok(root) => root,
        Err(detail) => {
            return persist_error_report(
                &args.out,
                JudgeStatus::InputError,
                judge_binary_sha256,
                None,
                Some(loaded.metadata.manifest_sha256),
                None,
                detail,
            );
        }
    };
    let library_home = match resolve_library_home_dir(
        &loaded.dir,
        Some(&cases_root),
        args.library_home.as_deref(),
    ) {
        Ok(dir) => dir,
        Err(detail) => {
            return persist_error_report(
                &args.out,
                JudgeStatus::InputError,
                judge_binary_sha256,
                None,
                Some(loaded.metadata.manifest_sha256),
                None,
                detail,
            );
        }
    };
    let repo_root = args
        .repo_root
        .as_deref()
        .map(Path::to_path_buf)
        .or_else(|| detect_repo_root(&[&loaded.dir, &cases_root, &library_home]));
    let Some(repo_root) = repo_root else {
        return persist_error_report(
            &args.out,
            JudgeStatus::InputError,
            judge_binary_sha256,
            None,
            Some(loaded.metadata.manifest_sha256),
            None,
            "cannot locate enclosing Git repo root for formatter provenance; pass --repo-root"
                .to_owned(),
        );
    };

    let responses_path = resolve_responses_path(&args.responses);
    let batch_request = match load_or_build_batch_request(
        &loaded.manifest,
        &loaded.metadata.manifest_sha256,
        &library_home,
        &args.responses,
        args.requests.as_deref(),
    ) {
        Ok(req) => req,
        Err((status, detail)) => {
            return persist_error_report(
                &args.out,
                status,
                judge_binary_sha256,
                None,
                Some(loaded.metadata.manifest_sha256),
                None,
                detail,
            );
        }
    };

    if batch_request.end.manifest_sha256 != loaded.metadata.manifest_sha256 {
        let detail = format!(
            "stale request manifest_sha256: requests={} baseline={}",
            batch_request.end.manifest_sha256, loaded.metadata.manifest_sha256
        );
        return persist_error_report(
            &args.out,
            JudgeStatus::StaleOrIdentityMismatch,
            judge_binary_sha256,
            None,
            Some(loaded.metadata.manifest_sha256),
            Some(batch_request.end.batch_digest),
            detail,
        );
    }

    let response_file = match File::open(&responses_path) {
        Ok(file) => file,
        Err(error) => {
            return persist_error_report(
                &args.out,
                JudgeStatus::IncompleteTransport,
                judge_binary_sha256,
                None,
                Some(loaded.metadata.manifest_sha256),
                Some(batch_request.end.batch_digest),
                format!(
                    "cannot open responses file {}: {error}",
                    responses_path.display()
                ),
            );
        }
    };

    let response_set = match read_batch_responses(&batch_request, BufReader::new(response_file)) {
        Ok(set) => set,
        Err(detail) => {
            let status = classify_transport_error(&detail);
            return persist_error_report(
                &args.out,
                status,
                judge_binary_sha256,
                None,
                Some(loaded.metadata.manifest_sha256),
                Some(batch_request.end.batch_digest),
                detail,
            );
        }
    };

    let formatter = match InProcessA3Formatter::from_current_process(&library_home, &repo_root) {
        Ok(fmt) => fmt,
        Err(detail) => {
            return persist_error_report(
                &args.out,
                JudgeStatus::InputError,
                judge_binary_sha256,
                Some(response_set.end.provider),
                Some(loaded.metadata.manifest_sha256),
                Some(batch_request.end.batch_digest),
                detail,
            );
        }
    };

    let owned_baselines = match load_owned_baseline_artifacts(
        &loaded.dir,
        &loaded.results,
        &loaded.manifest,
        &cases_root,
        Some(&repo_root),
    ) {
        Ok(items) => items,
        Err(detail) => {
            return persist_error_report(
                &args.out,
                JudgeStatus::BaselineCorrupt,
                judge_binary_sha256,
                Some(response_set.end.provider),
                Some(loaded.metadata.manifest_sha256),
                Some(batch_request.end.batch_digest),
                detail,
            );
        }
    };

    let baseline_inputs: Vec<BaselineCaseInput<'_>> = owned_baselines
        .iter()
        .map(OwnedBaselineArtifacts::as_input)
        .collect();

    let requests_by_id: BTreeMap<&str, &BatchCaseRequest> = batch_request
        .cases
        .iter()
        .map(|req| (req.case_id.as_str(), req))
        .collect();
    let empty_reanalysis: Vec<RecordedDiagnostic> = Vec::new();
    let mut candidate_records: Vec<CandidateRecord<'_>> =
        Vec::with_capacity(response_set.responses.len());
    for response in &response_set.responses {
        let Some(req) = requests_by_id.get(response.case_id.as_str()).copied() else {
            return persist_error_report(
                &args.out,
                JudgeStatus::StaleOrIdentityMismatch,
                judge_binary_sha256,
                Some(response_set.end.provider.clone()),
                Some(loaded.metadata.manifest_sha256),
                Some(batch_request.end.batch_digest),
                format!(
                    "response case_id '{}' missing from request batch",
                    response.case_id
                ),
            );
        };
        candidate_records.push(response_to_candidate_record(
            req,
            response,
            &response_set,
            &empty_reanalysis,
        ));
    }

    let diff_limits = DiffLimits {
        max_bytes: args.diff_max_bytes,
        max_lines: args.diff_max_lines,
        ..DiffLimits::default()
    };
    let compare_report = compare_case_set(
        &loaded.metadata,
        &baseline_inputs,
        &candidate_records,
        &formatter,
        diff_limits,
    );

    let retained_failure_count = persist_rows_and_failure_diffs(
        &args.out,
        &compare_report.summary.rows,
        &compare_report.retained_artifacts,
    )?;

    let (status, detail) = match compare_report.summary.verdict {
        RunVerdict::Pass => (JudgeStatus::Pass, None),
        RunVerdict::BaselineBlocked => (
            JudgeStatus::BaselineBlocked,
            Some(
                compare_report
                    .summary
                    .baseline_blocked
                    .as_ref()
                    .map_or_else(
                        || "baseline blocked before scoring".to_owned(),
                        |reason| format!("baseline_blocked: {reason:?}"),
                    ),
            ),
        ),
        RunVerdict::Fail => (
            JudgeStatus::Fail,
            Some(format!(
                "{} row failure(s), {} set integrity error(s)",
                compare_report.summary.failed_count,
                compare_report.summary.set_errors.len()
            )),
        ),
    };

    let report = JudgeReport {
        schema: JUDGE_REPORT_SCHEMA_VERSION,
        status,
        judge_binary_sha256,
        candidate_provider: Some(response_set.end.provider),
        manifest_sha256: Some(loaded.metadata.manifest_sha256),
        batch_digest: Some(batch_request.end.batch_digest),
        retained_failure_count,
        detail: detail.clone(),
        compare: Some(compare_report.summary),
    };
    write_json_file(&args.out.join(JUDGE_SUMMARY_FILE), &report)?;

    match status {
        JudgeStatus::Pass => Ok(report),
        _ => Err(format!(
            "judge {}: {}",
            status.as_str(),
            detail.unwrap_or_else(|| "comparison failed".to_owned())
        )),
    }
}

/// Owned byte buffers backing borrowed B2 [`BaselineCaseInput`] entries.
pub struct OwnedBaselineArtifacts<'a> {
    pub row: &'a faber_corpus::native_roundtrip::snapshot::BaselineResultRow,
    pub inventory: &'a faber_corpus::native_roundtrip::inventory::InventoryEntry,
    pub original_source: Vec<u8>,
    pub raw_program: Option<Vec<u8>>,
    pub raw_test: Option<Vec<u8>>,
    pub reconstructed: Option<Vec<u8>>,
    pub canonical: Option<Vec<u8>>,
}

impl<'a> OwnedBaselineArtifacts<'a> {
    /// Borrow this entry as a B2 [`BaselineCaseInput`].
    #[must_use]
    pub fn as_input(&self) -> BaselineCaseInput<'_> {
        BaselineCaseInput {
            row: self.row,
            inventory: Some(self.inventory),
            original_source: &self.original_source,
            raw_program: self.raw_program.as_deref(),
            raw_test: self.raw_test.as_deref(),
            reconstructed: self.reconstructed.as_deref(),
            canonical: self.canonical.as_deref(),
        }
    }
}

/// Load and hash-verify original inputs and baseline blobs for every row.
///
/// # Errors
///
/// Fails closed if any original input or referenced blob is missing, escapes containment, or
/// fails SHA-256 verification.
pub fn load_owned_baseline_artifacts<'a>(
    baseline_dir: &Path,
    results: &'a [faber_corpus::native_roundtrip::snapshot::BaselineResultRow],
    manifest: &'a [faber_corpus::native_roundtrip::inventory::InventoryEntry],
    cases_root: &Path,
    repo_root: Option<&Path>,
) -> Result<Vec<OwnedBaselineArtifacts<'a>>, String> {
    let mut items = Vec::with_capacity(results.len());
    for (inv, row) in manifest.iter().zip(results.iter()) {
        let original_source = read_verified_original_source(inv, cases_root, repo_root)?;
        let raw_program = row
            .raw_program
            .as_ref()
            .map(|blob| read_verified_blob(baseline_dir, blob))
            .transpose()?;
        let raw_test = row
            .raw_test
            .as_ref()
            .map(|blob| read_verified_blob(baseline_dir, blob))
            .transpose()?;
        let reconstructed = row
            .reconstructed
            .as_ref()
            .map(|blob| read_verified_blob(baseline_dir, blob))
            .transpose()?;
        let canonical = row
            .canonical
            .as_ref()
            .map(|blob| read_verified_blob(baseline_dir, blob))
            .transpose()?;
        items.push(OwnedBaselineArtifacts {
            row,
            inventory: inv,
            original_source,
            raw_program,
            raw_test,
            reconstructed,
            canonical,
        });
    }
    Ok(items)
}

fn resolve_responses_path(responses_arg: &Path) -> PathBuf {
    if responses_arg.is_file() {
        responses_arg.to_path_buf()
    } else {
        responses_arg.join(RESPONSES_FILE)
    }
}

fn load_or_build_batch_request(
    manifest: &[faber_corpus::native_roundtrip::inventory::InventoryEntry],
    manifest_sha256: &str,
    library_home: &Path,
    responses_arg: &Path,
    explicit_requests: Option<&Path>,
) -> Result<BatchRequest, (JudgeStatus, String)> {
    let candidate_path = explicit_requests.map(Path::to_path_buf).or_else(|| {
        if responses_arg.is_file() {
            responses_arg
                .parent()
                .map(|dir| dir.join(REQUESTS_FILE))
                .filter(|path| path.is_file())
        } else {
            let direct = responses_arg.join(REQUESTS_FILE);
            if direct.is_file() {
                return Some(direct);
            }
            if responses_arg.file_name() == Some(std::ffi::OsStr::new(OUTPUT_SUBDIR)) {
                return responses_arg
                    .parent()
                    .map(|dir| dir.join(REQUESTS_FILE))
                    .filter(|path| path.is_file());
            }
            None
        }
    });

    if let Some(path) = candidate_path {
        let file = File::open(&path).map_err(|error| {
            (
                JudgeStatus::IncompleteTransport,
                format!("cannot open requests file {}: {error}", path.display()),
            )
        })?;
        return read_batch_requests(BufReader::new(file))
            .map_err(|detail| (classify_transport_error(&detail), detail));
    }

    let library_context_sha =
        hash_library_tree(library_home).map_err(|detail| (JudgeStatus::InputError, detail))?;
    BatchRequest::from_inventory(manifest, manifest_sha256, &library_context_sha)
        .map_err(|detail| (JudgeStatus::StaleOrIdentityMismatch, detail))
}

fn classify_transport_error(detail: &str) -> JudgeStatus {
    let lower = detail.to_ascii_lowercase();
    if lower.contains("stale")
        || lower.contains("sha256 mismatch")
        || lower.contains("locale mismatch")
        || lower.contains("logical_path mismatch")
        || lower.contains("provider does not match")
        || lower.contains("missing response")
        || lower.contains("extra response")
    {
        JudgeStatus::StaleOrIdentityMismatch
    } else if lower.contains("incomplete")
        || lower.contains("missing terminal")
        || lower.contains("missing trailing newline")
        || lower.contains("trailing record")
    {
        JudgeStatus::IncompleteTransport
    } else {
        JudgeStatus::CorruptTransport
    }
}

fn persist_error_report(
    out_dir: &Path,
    status: JudgeStatus,
    judge_binary_sha256: Option<String>,
    candidate_provider: Option<ProviderInfo>,
    manifest_sha256: Option<String>,
    batch_digest: Option<String>,
    detail: String,
) -> Result<JudgeReport, String> {
    let report = JudgeReport {
        schema: JUDGE_REPORT_SCHEMA_VERSION,
        status,
        judge_binary_sha256,
        candidate_provider,
        manifest_sha256,
        batch_digest,
        retained_failure_count: 0,
        detail: Some(detail.clone()),
        compare: None,
    };
    write_json_file(&out_dir.join(JUDGE_SUMMARY_FILE), &report)?;
    Err(format!("judge {}: {detail}", status.as_str()))
}

fn persist_rows_and_failure_diffs(
    out_dir: &Path,
    rows: &[RowComparisonSummary],
    artifacts: &BTreeMap<String, RetainedRawArtifacts>,
) -> Result<usize, String> {
    let mut jsonl = String::new();
    let mut retained_count = 0usize;
    let diffs_root = out_dir.join(JUDGE_DIFFS_DIR);

    for row in rows {
        let line = serde_json::to_string(row)
            .map_err(|error| format!("cannot serialize judge row {}: {error}", row.path))?;
        jsonl.push_str(&line);
        jsonl.push('\n');

        if row.verdict == RowVerdict::Mismatch {
            retained_count += 1;
            let case_dir = diffs_root.join(sanitize_case_id_for_dir(&row.case_id));
            fs::create_dir_all(&case_dir).map_err(|error| {
                format!("cannot create diff dir {}: {error}", case_dir.display())
            })?;
            write_json_file(&case_dir.join("summary.json"), row)?;
            if let Some(diff) = row.diff.as_ref() {
                fs::write(case_dir.join("diff.txt"), &diff.preview).map_err(|error| {
                    format!(
                        "cannot write diff preview {}/diff.txt: {error}",
                        case_dir.display()
                    )
                })?;
            }
            if let Some(raw) = artifacts.get(&row.path) {
                write_optional_artifact(
                    &case_dir,
                    "ref_raw_program.fab",
                    raw.ref_raw_program.as_deref(),
                )?;
                write_optional_artifact(
                    &case_dir,
                    "ref_raw_test.fab",
                    raw.ref_raw_test.as_deref(),
                )?;
                write_optional_artifact(
                    &case_dir,
                    "ref_reconstructed.fab",
                    raw.ref_reconstructed.as_deref(),
                )?;
                write_optional_artifact(
                    &case_dir,
                    "ref_canonical.fab",
                    raw.ref_canonical.as_deref(),
                )?;
                write_optional_artifact(
                    &case_dir,
                    "cand_raw_program.fab",
                    raw.cand_raw_program.as_deref(),
                )?;
                write_optional_artifact(
                    &case_dir,
                    "cand_raw_test.fab",
                    raw.cand_raw_test.as_deref(),
                )?;
                write_optional_artifact(
                    &case_dir,
                    "cand_reconstructed.fab",
                    raw.cand_reconstructed.as_deref(),
                )?;
                write_optional_artifact(
                    &case_dir,
                    "cand_canonical.fab",
                    raw.cand_canonical.as_deref(),
                )?;
            }
        }
    }

    fs::write(out_dir.join(JUDGE_ROWS_FILE), jsonl)
        .map_err(|error| format!("cannot write {JUDGE_ROWS_FILE}: {error}"))?;
    Ok(retained_count)
}

fn write_optional_artifact(dir: &Path, filename: &str, bytes: Option<&[u8]>) -> Result<(), String> {
    let Some(data) = bytes else {
        return Ok(());
    };
    fs::write(dir.join(filename), data)
        .map_err(|error| format!("cannot write {}/{filename}: {error}", dir.display()))
}
