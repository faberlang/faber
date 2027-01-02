//! Shared verified baseline loading, path resolution, hashing, and JSON/JSONL helpers for the
//! Phase B `native_roundtrip` CLI adapters.

use faber_corpus::native_roundtrip::compare::{CandidateRecord, CandidateStatus};
use faber_corpus::native_roundtrip::inventory::InventoryEntry;
use faber_corpus::native_roundtrip::normalize::BlobRef;
use faber_corpus::native_roundtrip::protocol::{
    BatchCaseRequest, BatchResponseSet, CandidateCaseResponse, CandidateOutcome, CandidateStage,
    ProviderInfo,
};
use faber_corpus::native_roundtrip::reference::{RecordedDiagnostic, ReferenceStage};
use faber_corpus::native_roundtrip::snapshot::{
    BaselineResultRow, MANIFEST_FILE, RESULTS_FILE, SnapshotMetadata, VerifyOptions,
    verify_snapshot,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Loaded and offline-verified baseline snapshot artifacts.
#[derive(Debug, Clone)]
pub struct LoadedBaseline {
    /// Canonicalized snapshot directory path.
    pub dir: PathBuf,
    /// Verified snapshot metadata from `snapshot.json`.
    pub metadata: SnapshotMetadata,
    /// Sorted inventory entries parsed from `manifest.jsonl`.
    pub manifest: Vec<InventoryEntry>,
    /// Sorted baseline result rows parsed from `results.jsonl`.
    pub results: Vec<BaselineResultRow>,
}

/// Verify `baseline_dir` offline and load `snapshot.json`, `manifest.jsonl`, and `results.jsonl`.
///
/// # Errors
///
/// Fails closed if offline verification fails or any artifact cannot be read or parsed.
pub fn load_verified_baseline(baseline_dir: &Path) -> Result<LoadedBaseline, String> {
    let dir = fs::canonicalize(baseline_dir).map_err(|error| {
        format!(
            "cannot resolve baseline directory {}: {error}",
            baseline_dir.display()
        )
    })?;
    let report = verify_snapshot(
        &dir,
        &VerifyOptions {
            offline: true,
            ..VerifyOptions::default()
        },
    )?;

    let manifest_bytes = fs::read(dir.join(MANIFEST_FILE))
        .map_err(|error| format!("cannot read {MANIFEST_FILE}: {error}"))?;
    let manifest_sha = handroll::sha256_hex(&manifest_bytes);
    if manifest_sha != report.metadata.manifest_sha256 {
        return Err(format!(
            "manifest.jsonl digest changed during load: actual {manifest_sha} != recorded {}",
            report.metadata.manifest_sha256
        ));
    }

    let manifest: Vec<InventoryEntry> = parse_jsonl_bytes(&manifest_bytes, MANIFEST_FILE)?;
    let results_bytes = fs::read(dir.join(RESULTS_FILE))
        .map_err(|error| format!("cannot read {RESULTS_FILE}: {error}"))?;
    let results_sha = handroll::sha256_hex(&results_bytes);
    if results_sha != report.metadata.results_sha256 {
        return Err(format!(
            "results.jsonl digest changed during load: actual {results_sha} != recorded {}",
            report.metadata.results_sha256
        ));
    }
    let results: Vec<BaselineResultRow> = parse_jsonl_bytes(&results_bytes, RESULTS_FILE)?;
    if manifest.len() != results.len() {
        return Err(format!(
            "baseline manifest/results row count mismatch: {} != {}",
            manifest.len(),
            results.len()
        ));
    }

    Ok(LoadedBaseline {
        dir,
        metadata: report.metadata,
        manifest,
        results,
    })
}

/// Locate the nearest enclosing Git checkout root starting from `start`.
#[must_use]
pub fn find_repo_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join(".git").exists())
        .map(Path::to_path_buf)
}

/// Resolve the repository root from explicit path hints or current working directory.
#[must_use]
pub fn detect_repo_root(hints: &[&Path]) -> Option<PathBuf> {
    for hint in hints {
        let abs = if hint.is_absolute() {
            hint.to_path_buf()
        } else {
            std::env::current_dir().map_or_else(|_| hint.to_path_buf(), |cwd| cwd.join(hint))
        };
        if let Some(root) = find_repo_root(&abs) {
            return Some(root);
        }
    }
    std::env::current_dir()
        .ok()
        .and_then(|cwd| find_repo_root(&cwd))
}

/// Resolve `suite_root` (the directory containing `corpus.toml`) for a baseline.
///
/// # Errors
///
/// Fails closed if neither `--suite-root` nor an enclosing repo containing `metadata.suite` can
/// be resolved, or if `corpus.toml` is missing.
pub fn resolve_suite_root_for_baseline(
    metadata: &SnapshotMetadata,
    baseline_dir: &Path,
    override_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(dir) = override_dir {
        let canonical = fs::canonicalize(dir)
            .map_err(|error| format!("cannot resolve --suite-root {}: {error}", dir.display()))?;
        if !canonical.join("corpus.toml").is_file() {
            return Err(format!(
                "--suite-root does not contain corpus.toml: {}",
                canonical.display()
            ));
        }
        return Ok(canonical);
    }

    let repo_root = detect_repo_root(&[baseline_dir]).ok_or_else(|| {
        "cannot locate enclosing Git repo root to resolve suite root; pass --suite-root".to_owned()
    })?;
    let suite_dir = repo_root.join(&metadata.suite);
    if !suite_dir.join("corpus.toml").is_file() {
        return Err(format!(
            "suite directory {} does not contain corpus.toml; pass --suite-root",
            suite_dir.display()
        ));
    }
    fs::canonicalize(&suite_dir).map_err(|error| {
        format!(
            "cannot resolve suite directory {}: {error}",
            suite_dir.display()
        )
    })
}

/// Resolve `cases_root` for a baseline using `--cases-root` when provided, otherwise resolving
/// `<repo_root>/<suite>` and reading `corpus.toml`'s `cases_dir`.
///
/// # Errors
///
/// Fails closed if neither `--cases-root` nor an enclosing repo containing `metadata.suite` can
/// be resolved.
pub fn resolve_cases_root_for_baseline(
    metadata: &SnapshotMetadata,
    baseline_dir: &Path,
    override_dir: Option<&Path>,
    repo_root_override: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(dir) = override_dir {
        let canonical = fs::canonicalize(dir)
            .map_err(|error| format!("cannot resolve --cases-root {}: {error}", dir.display()))?;
        if !canonical.is_dir() {
            return Err(format!(
                "--cases-root is not a directory: {}",
                canonical.display()
            ));
        }
        return Ok(canonical);
    }

    let repo_root = match repo_root_override {
        Some(root) => fs::canonicalize(root)
            .map_err(|error| format!("cannot resolve --repo-root {}: {error}", root.display()))?,
        None => detect_repo_root(&[baseline_dir]).ok_or_else(|| {
            "cannot locate enclosing Git repo root to resolve suite cases_dir; pass --cases-root"
                .to_owned()
        })?,
    };
    let suite_dir = repo_root.join(&metadata.suite);
    if !suite_dir.is_dir() {
        return Err(format!(
            "suite directory {} does not exist; pass --cases-root",
            suite_dir.display()
        ));
    }
    let suite_abs = fs::canonicalize(&suite_dir).map_err(|error| {
        format!(
            "cannot resolve suite directory {}: {error}",
            suite_dir.display()
        )
    })?;
    let cases_dir = read_suite_cases_dir(&suite_abs)?;
    let cases_root = fs::canonicalize(suite_abs.join(&cases_dir))
        .map_err(|error| format!("cannot resolve cases_dir {}: {error}", cases_dir.display()))?;
    if !cases_root.starts_with(&suite_abs) {
        return Err(format!(
            "cases_dir symlink escapes suite root: {}",
            cases_dir.display()
        ));
    }
    if !cases_root.is_dir() {
        return Err(format!(
            "resolved cases_dir is not a directory: {}",
            cases_root.display()
        ));
    }
    Ok(cases_root)
}

#[derive(Deserialize)]
struct SuiteManifestHeader {
    version: u32,
    cases_dir: PathBuf,
}

fn read_suite_cases_dir(suite_dir: &Path) -> Result<PathBuf, String> {
    let manifest_path = suite_dir.join("corpus.toml");
    let text = fs::read_to_string(&manifest_path)
        .map_err(|error| format!("cannot read {}: {error}", manifest_path.display()))?;
    let header: SuiteManifestHeader = toml::from_str(&text)
        .map_err(|error| format!("invalid {}: {error}", manifest_path.display()))?;
    if header.version != 1 {
        return Err(format!(
            "unsupported corpus.toml version {} in {}",
            header.version,
            manifest_path.display()
        ));
    }
    if header.cases_dir.is_absolute()
        || header
            .cases_dir
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "cases_dir must stay relative to suite root in {}",
            manifest_path.display()
        ));
    }
    Ok(header.cases_dir)
}

/// Resolve the effective library home directory from `--library-home` or `<repo_root>/native`.
///
/// # Errors
///
/// Fails closed if the directory cannot be resolved or is not a directory.
pub fn resolve_library_home_dir(
    baseline_dir: &Path,
    cases_root: Option<&Path>,
    override_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let candidate = if let Some(dir) = override_dir {
        dir.to_path_buf()
    } else {
        let hints: Vec<&Path> = match cases_root {
            Some(cases) => vec![cases, baseline_dir],
            None => vec![baseline_dir],
        };
        let repo_root = detect_repo_root(&hints).ok_or_else(|| {
            "cannot infer default library home without enclosing Git repository root; pass --library-home"
                .to_owned()
        })?;
        repo_root.join("native")
    };
    let canonical = fs::canonicalize(&candidate).map_err(|error| {
        format!(
            "cannot resolve library home {}: {error}",
            candidate.display()
        )
    })?;
    if !canonical.is_dir() {
        return Err(format!(
            "library home is not a directory: {}",
            canonical.display()
        ));
    }
    Ok(canonical)
}

/// Resolve a baseline case's original input file safely inside `cases_root` (checking `path`
/// under `repo_root` when present, or `case_id` under `cases_root`), rejecting symlink escapes.
///
/// # Errors
///
/// Fails closed if the file does not exist, escapes `cases_root`, or fails SHA-256 verification.
pub fn read_verified_original_source(
    inv: &InventoryEntry,
    cases_root: &Path,
    repo_root: Option<&Path>,
) -> Result<Vec<u8>, String> {
    let cases_abs = fs::canonicalize(cases_root).map_err(|error| {
        format!(
            "cannot resolve cases root {}: {error}",
            cases_root.display()
        )
    })?;
    let by_case_id = cases_abs.join(&inv.case_id);
    let candidate = if by_case_id.is_file() {
        by_case_id
    } else if let Some(root) = repo_root {
        let by_repo_path = root.join(&inv.path);
        if by_repo_path.is_file() {
            by_repo_path
        } else {
            by_case_id
        }
    } else {
        by_case_id
    };

    let canonical = fs::canonicalize(&candidate).map_err(|error| {
        format!(
            "{}: cannot resolve original input {}: {error}",
            inv.case_id,
            candidate.display()
        )
    })?;
    if !canonical.starts_with(&cases_abs) {
        return Err(format!(
            "{}: original input {} escapes cases root {}",
            inv.case_id,
            canonical.display(),
            cases_abs.display()
        ));
    }
    let bytes = fs::read(&canonical).map_err(|error| {
        format!(
            "{}: cannot read original input {}: {error}",
            inv.case_id,
            canonical.display()
        )
    })?;
    let actual_sha = handroll::sha256_hex(&bytes);
    if actual_sha != inv.input_sha256 {
        return Err(format!(
            "{}: stale original input sha256 (actual {actual_sha} != manifest {})",
            inv.case_id, inv.input_sha256
        ));
    }
    Ok(bytes)
}

/// Read and verify a content-addressed baseline blob under `baseline_dir`, rejecting symlink
/// escapes, path mismatches, length mismatches, and hash mismatches.
///
/// # Errors
///
/// Returns a descriptive error on any integrity or containment violation.
pub fn read_verified_blob(baseline_dir: &Path, blob_ref: &BlobRef) -> Result<Vec<u8>, String> {
    if !is_sha256_hex(&blob_ref.sha256) {
        return Err(format!("invalid blob sha256 digest: {}", blob_ref.sha256));
    }
    let expected_rel = blob_relative_path(&blob_ref.sha256);
    if blob_ref.blob != expected_rel {
        return Err(format!(
            "blob path '{}' does not match canonical '{expected_rel}'",
            blob_ref.blob
        ));
    }
    let base_abs = fs::canonicalize(baseline_dir).map_err(|error| {
        format!(
            "cannot resolve baseline directory {}: {error}",
            baseline_dir.display()
        )
    })?;
    let resolved = fs::canonicalize(base_abs.join(&blob_ref.blob)).map_err(|error| {
        format!(
            "cannot resolve blob {}: {error}",
            base_abs.join(&blob_ref.blob).display()
        )
    })?;
    if !resolved.starts_with(&base_abs) {
        return Err(format!(
            "blob {} escapes baseline directory {}",
            blob_ref.blob,
            base_abs.display()
        ));
    }
    let bytes = fs::read(&resolved)
        .map_err(|error| format!("cannot read blob {}: {error}", blob_ref.blob))?;
    if bytes.len() != blob_ref.bytes {
        return Err(format!(
            "blob {} length mismatch: actual {} != recorded {}",
            blob_ref.blob,
            bytes.len(),
            blob_ref.bytes
        ));
    }
    let actual_sha = handroll::sha256_hex(&bytes);
    if actual_sha != blob_ref.sha256 {
        return Err(format!(
            "blob {} sha256 mismatch: actual {actual_sha} != recorded {}",
            blob_ref.blob, blob_ref.sha256
        ));
    }
    Ok(bytes)
}

/// Convert a validated B1 [`CandidateCaseResponse`] and its matching [`BatchCaseRequest`] into
/// a borrowed B2 [`CandidateRecord`] without supplying any expected/oracle or canonical data.
#[must_use]
pub fn response_to_candidate_record<'a>(
    request: &'a BatchCaseRequest,
    response: &'a CandidateCaseResponse,
    response_set: &'a BatchResponseSet,
    empty_reanalysis_diags: &'a [RecordedDiagnostic],
) -> CandidateRecord<'a> {
    let stage = reference_stage_from_candidate(response.stage);
    let status = candidate_status_from_outcome(response.outcome, response.stage);
    CandidateRecord {
        path: response.logical_path.as_str(),
        case_id: response.case_id.as_str(),
        input_sha256: response.original_sha256.as_str(),
        locale: response.locale.as_str(),
        sections: None,
        has_program: request.section_roles.has_program,
        has_test_section: request.section_roles.has_test_section,
        test_only: request.section_roles.test_only,
        baseline_manifest_sha256: Some(response_set.end.manifest_sha256.as_str()),
        baseline_results_sha256: None,
        status,
        stage,
        program_flags: response.program_flags,
        test_flags: response.test_flags,
        raw_program: response
            .raw_program
            .as_ref()
            .map(|body| body.body.as_bytes()),
        raw_test: response.raw_test.as_ref().map(|body| body.body.as_bytes()),
        used_recovery: false,
        generator_substituted: response.provenance.generator_substituted,
        source_diagnostics: response.source_diagnostics.as_slice(),
        post_source_diagnostics: response.post_source_diagnostics.as_slice(),
        reanalysis_diagnostics: empty_reanalysis_diags,
        detail: response.reason.as_deref(),
    }
}

/// Map B1 [`CandidateOutcome`] and [`CandidateStage`] onto B2 [`CandidateStatus`], keeping
/// unsupported, post-source, and infrastructure failures distinct.
#[must_use]
pub const fn candidate_status_from_outcome(
    outcome: CandidateOutcome,
    stage: CandidateStage,
) -> CandidateStatus {
    match outcome {
        CandidateOutcome::Emitted => CandidateStatus::Emitted,
        CandidateOutcome::SourceError => CandidateStatus::Rejected,
        CandidateOutcome::Unsupported => CandidateStatus::Unsupported,
        CandidateOutcome::Failed => match stage {
            CandidateStage::Emit | CandidateStage::CommentPreserve | CandidateStage::Revalidate => {
                CandidateStatus::PostSourceFailed
            }
            CandidateStage::Prepare
            | CandidateStage::SourceAnalysis
            | CandidateStage::Complete
            | CandidateStage::Io => CandidateStatus::InfrastructureError,
        },
    }
}

/// Map B1 [`CandidateStage`] onto B2 [`ReferenceStage`].
#[must_use]
pub const fn reference_stage_from_candidate(stage: CandidateStage) -> ReferenceStage {
    match stage {
        CandidateStage::Prepare => ReferenceStage::Prepare,
        CandidateStage::SourceAnalysis => ReferenceStage::SourceAnalysis,
        CandidateStage::Emit => ReferenceStage::Emit,
        CandidateStage::CommentPreserve => ReferenceStage::CommentPreserve,
        CandidateStage::Revalidate => ReferenceStage::Revalidate,
        CandidateStage::Complete => ReferenceStage::Complete,
        CandidateStage::Io => ReferenceStage::Io,
    }
}

/// Build the default [`ProviderInfo`] describing an independent Rust reference control run
/// matching the baseline snapshot's recorded runner identity.
#[must_use]
pub fn reference_provider_info(
    metadata: &SnapshotMetadata,
    name_override: Option<&str>,
    version_override: Option<&str>,
    revision_override: Option<&str>,
) -> ProviderInfo {
    ProviderInfo {
        name: name_override.unwrap_or("rust_reference").to_owned(),
        version: version_override
            .unwrap_or(env!("CARGO_PKG_VERSION"))
            .to_owned(),
        revision: revision_override
            .unwrap_or(metadata.git_revision.as_str())
            .to_owned(),
        binary_sha256: Some(metadata.runner_binary_sha256.clone()),
    }
}

/// Compute the deterministic tree SHA-256 of `root`, matching B1's `copy_and_hash_tree` order
/// and symlink containment rules.
///
/// # Errors
///
/// Fails closed if `root` cannot be read or contains symlinks escaping `root`.
pub fn hash_library_tree(root: &Path) -> Result<String, String> {
    let canonical = fs::canonicalize(root)
        .map_err(|error| format!("cannot resolve directory {}: {error}", root.display()))?;
    if !canonical.is_dir() {
        return Err(format!("path is not a directory: {}", canonical.display()));
    }
    let mut visited_dirs = std::collections::BTreeSet::new();
    let mut entries = BTreeMap::new();
    collect_regular_files(
        &canonical,
        &canonical,
        Path::new(""),
        &mut visited_dirs,
        &mut entries,
    )?;
    let mut buf = String::new();
    for (rel, sha) in entries {
        buf.push_str(&rel);
        buf.push('\0');
        buf.push_str(&sha);
        buf.push('\n');
    }
    Ok(handroll::sha256_hex(buf.as_bytes()))
}

/// Return the lowercase SHA-256 hex digest of `path`.
///
/// # Errors
///
/// Returns an error if the file cannot be read.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    Ok(handroll::sha256_hex(&bytes))
}

/// Parse a JSON file strictly.
///
/// # Errors
///
/// Returns an error if the file cannot be read or parsed.
#[cfg(test)]
pub fn read_json_file<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| format!("invalid JSON in {}: {error}", path.display()))
}

/// Write pretty-printed LF-terminated JSON to `path`, creating parent directories if needed.
///
/// # Errors
///
/// Returns an error if serialization or filesystem writes fail.
pub fn write_json_file<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            format!(
                "cannot create parent directory {}: {error}",
                parent.display()
            )
        })?;
    }
    let mut json = serde_json::to_string_pretty(value)
        .map_err(|error| format!("failed to serialize {}: {error}", path.display()))?;
    json.push('\n');
    fs::write(path, json).map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// Parse UTF-8 LF-delimited JSONL bytes.
///
/// # Errors
///
/// Fails closed on invalid UTF-8, empty lines, or malformed JSON.
pub fn parse_jsonl_bytes<T: for<'de> Deserialize<'de>>(
    bytes: &[u8],
    label: &str,
) -> Result<Vec<T>, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|error| format!("{label} is not valid UTF-8: {error}"))?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.is_empty() {
            return Err(format!("{label} contains empty line at line {}", idx + 1));
        }
        let row: T = serde_json::from_str(line)
            .map_err(|error| format!("invalid JSON in {label} at line {}: {error}", idx + 1))?;
        rows.push(row);
    }
    Ok(rows)
}

/// Return `true` iff `value` is exactly 64 lowercase hexadecimal ASCII characters.
#[must_use]
pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Canonical content-addressed relative blob path matching A2/A3/A6.
#[must_use]
pub fn blob_relative_path(sha256: &str) -> String {
    let prefix = sha256.get(..2).unwrap_or("00");
    format!("blobs/sha256/{prefix}/{sha256}.fab")
}

/// Sanitize a corpus case ID into a safe single directory component for failure diff storage.
#[must_use]
pub fn sanitize_case_id_for_dir(case_id: &str) -> String {
    let mut out = String::with_capacity(case_id.len());
    for ch in case_id.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let sha = handroll::sha256_hex(case_id.as_bytes());
    let short = sha.get(..8).unwrap_or("00000000");
    format!("{out}-{short}")
}

fn collect_regular_files(
    dir: &Path,
    root: &Path,
    rel_prefix: &Path,
    visited_dirs: &mut std::collections::BTreeSet<PathBuf>,
    out: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let canonical_dir = fs::canonicalize(dir)
        .map_err(|error| format!("cannot resolve library dir {}: {error}", dir.display()))?;
    if !canonical_dir.starts_with(root) {
        return Err(format!(
            "library directory symlink escapes library root: {}",
            dir.display()
        ));
    }
    if !visited_dirs.insert(canonical_dir.clone()) {
        return Ok(());
    }
    let mut entries = fs::read_dir(&canonical_dir)
        .map_err(|error| format!("cannot read directory {}: {error}", canonical_dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| {
            format!(
                "cannot iterate directory {}: {error}",
                canonical_dir.display()
            )
        })?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let name = entry.file_name();
        if name == ".git" || name == "target" {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|error| format!("cannot stat {}: {error}", path.display()))?;
        let resolved = if meta.file_type().is_symlink() {
            let target = fs::canonicalize(&path)
                .map_err(|error| format!("cannot resolve symlink {}: {error}", path.display()))?;
            if !target.starts_with(root) {
                return Err(format!(
                    "library symlink escapes library root: {}",
                    path.display()
                ));
            }
            target
        } else {
            path
        };
        let target_meta = fs::metadata(&resolved)
            .map_err(|error| format!("cannot stat {}: {error}", resolved.display()))?;
        let child_rel = rel_prefix.join(&name);
        if target_meta.is_dir() {
            collect_regular_files(&resolved, root, &child_rel, visited_dirs, out)?;
        } else if target_meta.is_file() {
            let rel = child_rel.to_string_lossy().replace('\\', "/");
            let sha = sha256_file(&resolved)?;
            out.insert(rel, sha);
        }
    }
    Ok(())
}
