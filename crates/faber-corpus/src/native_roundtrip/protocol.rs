//! Versioned JSONL batch request and raw candidate response protocol for native-frontend
//! roundtrip execution (Phase B · B1, `#5001`).
//!
//! Defines the transport contract between the corpus coordinator and any candidate frontend
//! worker (including the independent Rust reference control exporter) without requiring the
//! judge to compile:
//!
//! - Request stream (`requests.jsonl`): one `case` record per manifest entry (in any order)
//!   followed by a single mandatory terminal `end` record committing to `case_count`,
//!   `manifest_sha256`, `library_context_sha256`, and an order-independent `batch_digest`.
//! - Clean worker workspace: `inputs/<relative_input_path>` (exact original source bytes),
//!   `context/` (copied declared library context), optional `locale/` (copied sibling reader
//!   locale packs when present alongside `library_home`), fresh empty `output/`, and
//!   `requests.jsonl`.
//!   No corpus oracle, `corpus.toml`, expected outputs, target overrides, snapshots, or judged
//!   results are exported.
//! - Response stream (`responses.jsonl`): one `response` record per requested case (in any order)
//!   followed by a single mandatory terminal `end` record carrying the matching manifest digest,
//!   library context digest, response count, and provider identity.
//!
//! Both readers fail closed on missing terminal records, trailing records, incomplete writes
//! (missing trailing newline), oversized records, malformed JSON, unknown or oracle fields,
//! duplicate/extra/missing cases, identity/locale/context mismatches, symlink escapes, stale
//! input digests, invalid A6 section flags, forged/substituted emission flags, raw section
//! framing passthrough, and invalid blob/body digests.

#[cfg(test)]
#[path = "protocol_test.rs"]
mod tests;

use crate::native_roundtrip::inventory::{INVENTORY_SCHEMA_VERSION, InventoryEntry};
use crate::native_roundtrip::normalize::{BlobRef, SectionEmitFlags};
use crate::native_roundtrip::outcome::NormalizationStatus;
use crate::native_roundtrip::reference::{
    RecordedDiagnostic, ReferenceStage, ReferenceStatus, blob_relative_path, is_sha256_hex,
};
use crate::native_roundtrip::snapshot::BaselineResultRow;
use crate::read_suite_manifest;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};

/// Protocol schema version carried by every request, response, and terminal JSONL record.
pub const PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Default maximum serialized UTF-8 byte length of a single JSONL record (16 MiB).
pub const MAX_RECORD_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum raw UTF-8 byte length of a single input file or emitted section body (4 MiB).
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum number of case records permitted in one batch stream.
pub const MAX_BATCH_CASES: usize = 100_000;

/// Default maximum number of structured diagnostics permitted in one response record.
pub const MAX_DIAGNOSTICS_PER_CASE: usize = 1_024;

/// Default maximum UTF-8 byte length of a diagnostic/provider/reason metadata field (64 KiB).
pub const MAX_FIELD_BYTES: usize = 64 * 1024;

/// Default maximum UTF-8 byte length of a logical path, relative path, or case identifier.
pub const MAX_PATH_BYTES: usize = 4_096;

/// Subdirectory inside a clean worker workspace holding exact original input files.
pub const INPUTS_SUBDIR: &str = "inputs";

/// Subdirectory inside a clean worker workspace holding the declared library context copy.
pub const CONTEXT_SUBDIR: &str = "context";

/// Subdirectory inside a clean worker workspace holding reader locale packs (`<repo_root>/locale`).
pub const LOCALE_SUBDIR: &str = "locale";

/// Fresh empty output root created inside a clean worker workspace.
pub const OUTPUT_SUBDIR: &str = "output";

/// Filename for the versioned request JSONL stream inside a clean worker workspace.
pub const REQUESTS_FILE: &str = "requests.jsonl";

/// Default filename for the versioned raw response JSONL stream.
pub const RESPONSES_FILE: &str = "responses.jsonl";

/// Explicit upper bounds enforced while writing and reading protocol streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtocolLimits {
    /// Maximum serialized byte length of a single JSONL line.
    pub max_record_bytes: usize,
    /// Maximum raw byte length of a single input file or emitted section body.
    pub max_body_bytes: usize,
    /// Maximum number of case records in a single batch (excluding the terminal `end` record).
    pub max_batch_cases: usize,
    /// Maximum total diagnostics (`source_diagnostics + post_source_diagnostics`) per response.
    pub max_diagnostics_per_case: usize,
    /// Maximum byte length of metadata strings (provider fields, reason, diagnostic fields).
    pub max_field_bytes: usize,
    /// Maximum byte length of `case_id`, `logical_path`, and `relative_input_path`.
    pub max_path_bytes: usize,
}

impl Default for ProtocolLimits {
    fn default() -> Self {
        Self {
            max_record_bytes: MAX_RECORD_BYTES,
            max_body_bytes: MAX_BODY_BYTES,
            max_batch_cases: MAX_BATCH_CASES,
            max_diagnostics_per_case: MAX_DIAGNOSTICS_PER_CASE,
            max_field_bytes: MAX_FIELD_BYTES,
            max_path_bytes: MAX_PATH_BYTES,
        }
    }
}

/// Structural section roles exposed to workers (never expected output sections).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SectionRoles {
    /// Whether a `+++ faber` program body is structurally present.
    pub has_program: bool,
    /// Whether a `+++ faber test` section is present.
    pub has_test_section: bool,
    /// Whether the input has a test section and no program body.
    pub test_only: bool,
}

impl SectionRoles {
    /// Construct section roles from an A1 [`InventoryEntry`].
    #[must_use]
    pub const fn from_inventory(entry: &InventoryEntry) -> Self {
        Self {
            has_program: entry.has_program,
            has_test_section: entry.has_test_section,
            test_only: entry.test_only,
        }
    }
}

/// One per-case request record carried in `requests.jsonl` (oracle-free).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchCaseRequest {
    /// Protocol schema version (`1`).
    pub schema: u32,
    /// Stable corpus case identifier (A1 `InventoryEntry::case_id`).
    pub case_id: String,
    /// Slash-separated relative logical path (A1 `InventoryEntry::path`).
    pub logical_path: String,
    /// Lowercase SHA-256 hex digest of the original raw source bytes (`InventoryEntry::input_sha256`).
    pub original_sha256: String,
    /// Resolved reader locale (`"en"`, `"la"`, etc.) from A1 `InventoryEntry::locale`.
    pub locale: String,
    /// Relative slash-separated path under `inputs/` containing the exact original source bytes.
    pub relative_input_path: String,
    /// Lowercase SHA-256 hex digest of the declared library context tree.
    pub library_context_sha256: String,
    /// Structural section roles present in the input document.
    pub section_roles: SectionRoles,
}

/// Mandatory terminal record closing a `requests.jsonl` stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchRequestEnd {
    /// Protocol schema version (`1`).
    pub schema: u32,
    /// Exact number of preceding `case` records.
    pub case_count: usize,
    /// Lowercase SHA-256 hex digest of the source A1 `manifest.jsonl` bytes.
    pub manifest_sha256: String,
    /// Lowercase SHA-256 hex digest of the declared library context tree.
    pub library_context_sha256: String,
    /// Order-independent SHA-256 digest over the sorted canonical set of case requests.
    pub batch_digest: String,
}

/// Wire envelope for one JSONL line in `requests.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RequestWireRecord {
    Case(BatchCaseRequest),
    End(BatchRequestEnd),
}

/// Validated request batch representing one complete manifest exchange.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchRequest {
    /// Case requests in stream order (on read) or caller-supplied order (on build).
    pub cases: Vec<BatchCaseRequest>,
    /// Verified terminal metadata closing the stream.
    pub end: BatchRequestEnd,
}

impl BatchRequest {
    /// Build a validated [`BatchRequest`] directly from A1 [`InventoryEntry`] rows, preserving
    /// caller order while computing an order-independent `batch_digest`.
    ///
    /// # Errors
    ///
    /// Fails closed on invalid schema, invalid or duplicate paths/case IDs, invalid locale or
    /// digests, or count exceeding `limits.max_batch_cases`.
    pub fn from_inventory_with_limits(
        entries: &[InventoryEntry],
        manifest_sha256: &str,
        library_context_sha256: &str,
        limits: &ProtocolLimits,
    ) -> Result<Self, String> {
        if entries.len() > limits.max_batch_cases {
            return Err(format!(
                "batch case count {} exceeds max_batch_cases {}",
                entries.len(),
                limits.max_batch_cases
            ));
        }
        validate_sha256("manifest_sha256", manifest_sha256)?;
        validate_sha256("library_context_sha256", library_context_sha256)?;

        let mut cases = Vec::with_capacity(entries.len());
        for inv in entries {
            if inv.schema != INVENTORY_SCHEMA_VERSION {
                return Err(format!(
                    "{}: unexpected inventory schema {} (expected {INVENTORY_SCHEMA_VERSION})",
                    inv.path, inv.schema
                ));
            }
            cases.push(BatchCaseRequest {
                schema: PROTOCOL_SCHEMA_VERSION,
                case_id: inv.case_id.clone(),
                logical_path: inv.path.clone(),
                original_sha256: inv.input_sha256.clone(),
                locale: inv.locale.clone(),
                relative_input_path: inv.case_id.clone(),
                library_context_sha256: library_context_sha256.to_owned(),
                section_roles: SectionRoles::from_inventory(inv),
            });
        }
        validate_case_request_set(&cases, library_context_sha256, limits)?;
        let batch_digest = compute_batch_digest(&cases);
        Ok(Self {
            end: BatchRequestEnd {
                schema: PROTOCOL_SCHEMA_VERSION,
                case_count: cases.len(),
                manifest_sha256: manifest_sha256.to_owned(),
                library_context_sha256: library_context_sha256.to_owned(),
                batch_digest,
            },
            cases,
        })
    }

    /// Build a validated [`BatchRequest`] from pre-constructed case requests using default limits.
    ///
    /// # Errors
    ///
    /// Same failure modes as [`Self::from_inventory_with_limits`].
    pub fn from_inventory(
        entries: &[InventoryEntry],
        manifest_sha256: &str,
        library_context_sha256: &str,
    ) -> Result<Self, String> {
        Self::from_inventory_with_limits(
            entries,
            manifest_sha256,
            library_context_sha256,
            &ProtocolLimits::default(),
        )
    }
}

/// Summary returned after creating a clean worker exchange workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedWorkspace {
    /// Clean workspace directory created for the worker.
    pub workspace_dir: PathBuf,
    /// Path to `inputs/` inside the workspace.
    pub inputs_dir: PathBuf,
    /// Path to `context/` inside the workspace.
    pub context_dir: PathBuf,
    /// Path to the fresh empty `output/` directory inside the workspace.
    pub output_dir: PathBuf,
    /// Path to `requests.jsonl` inside the workspace.
    pub requests_path: PathBuf,
    /// Validated request batch written to `requests.jsonl`.
    pub batch: BatchRequest,
}

/// Identity of the compiler/frontend implementation that produced candidate responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderInfo {
    /// Stable provider identifier (for example `"rust_reference"` or `"native_faber"`).
    pub name: String,
    /// Provider version string.
    pub version: String,
    /// Provider source/build revision (for example a git commit SHA).
    pub revision: String,
    /// Optional lowercase SHA-256 hex digest of the provider executable binary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_sha256: Option<String>,
}

/// Execution provenance attached to each candidate response (oracle-free).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseProvenance {
    /// Lowercase SHA-256 hex digest of the declared library context actually used.
    pub library_context_sha256: String,
    /// Effective reader/emitter locale used by the worker (must match request `locale`).
    pub effective_locale: String,
    /// Whether generated output was substituted by a probe rather than produced by the generator.
    pub generator_substituted: bool,
    /// Optional non-absolute execution lane identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane: Option<String>,
}

/// Explicit outcome classification returned by a candidate worker for one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateOutcome {
    /// Raw program and/or raw test body genuinely emitted with passing A6 section flags.
    Emitted,
    /// Structured source-phase error diagnostics returned (no emitted bodies).
    SourceError,
    /// Explicit unsupported construct, document structure, or capability refusal.
    Unsupported,
    /// Explicit pipeline, emitter, revalidation, or I/O failure.
    Failed,
}

impl CandidateOutcome {
    /// Return the stable lowercase string identifier for this outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Emitted => "emitted",
            Self::SourceError => "source_error",
            Self::Unsupported => "unsupported",
            Self::Failed => "failed",
        }
    }
}

/// Pipeline stage reached by a candidate worker for one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStage {
    /// Preparation, frontmatter split, locale, or library setup stage.
    Prepare,
    /// Input source lexing, parsing, or semantic analysis stage.
    SourceAnalysis,
    /// HIR-to-Faber emission stage.
    Emit,
    /// Inline comment preservation stage.
    CommentPreserve,
    /// Emitted-source reanalysis and meaning/structure revalidation stage.
    Revalidate,
    /// All applicable stages completed cleanly.
    Complete,
    /// Filesystem I/O or UTF-8 decoding stage.
    Io,
}

impl CandidateStage {
    /// Return the stable lowercase string identifier for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::SourceAnalysis => "source_analysis",
            Self::Emit => "emit",
            Self::CommentPreserve => "comment_preserve",
            Self::Revalidate => "revalidate",
            Self::Complete => "complete",
            Self::Io => "io",
        }
    }
}

/// Raw emitted section body carried inline in a candidate response (no pre-normalization).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawSectionBody {
    /// Exact UTF-8 text of the raw emitted section body.
    pub body: String,
    /// Lowercase 64-character SHA-256 hex digest of `body.as_bytes()`.
    pub sha256: String,
    /// Exact UTF-8 byte length of `body.as_bytes()`.
    pub bytes: usize,
}

impl RawSectionBody {
    /// Construct a [`RawSectionBody`] computing exact UTF-8 byte length and SHA-256 digest.
    #[must_use]
    pub fn from_utf8(body: String) -> Self {
        let bytes = body.len();
        let sha256 = handroll::sha256_hex(body.as_bytes());
        Self {
            body,
            sha256,
            bytes,
        }
    }
}

/// One per-case raw candidate response record carried in `responses.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateCaseResponse {
    /// Protocol schema version (`1`).
    pub schema: u32,
    /// Stable corpus case identifier matching the request.
    pub case_id: String,
    /// Logical slash-separated relative path matching the request.
    pub logical_path: String,
    /// Original raw input SHA-256 hex digest matching the request.
    pub original_sha256: String,
    /// Locale matching the request.
    pub locale: String,
    /// Provider identity that produced this response.
    pub provider: ProviderInfo,
    /// Execution provenance for this response.
    pub provenance: ResponseProvenance,
    /// Explicit outcome (`emitted`, `source_error`, `unsupported`, or `failed`).
    pub outcome: CandidateOutcome,
    /// Exact pipeline stage reached or failed.
    pub stage: CandidateStage,
    /// A6 execution provenance flags for the `+++ faber` program section, if attempted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program_flags: Option<SectionEmitFlags>,
    /// A6 execution provenance flags for the `+++ faber test` section, if attempted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_flags: Option<SectionEmitFlags>,
    /// Raw emitted `+++ faber` program body (`Some` iff `outcome == emitted && has_program`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_program: Option<RawSectionBody>,
    /// Raw emitted `+++ faber test` body (`Some` iff `outcome == emitted && has_test_section`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_test: Option<RawSectionBody>,
    /// Structured A6 diagnostics emitted during `prepare`, `source_analysis`, or `io`.
    #[serde(default)]
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Structured A6 diagnostics emitted during `emit`, `comment_preserve`, or `revalidate`.
    #[serde(default)]
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
    /// Oracle-free explanation for `unsupported` or `failed` outcomes (`None` for `emitted`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Mandatory terminal record closing a `responses.jsonl` stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchResponseEnd {
    /// Protocol schema version (`1`).
    pub schema: u32,
    /// Exact number of preceding `response` records.
    pub response_count: usize,
    /// Lowercase SHA-256 hex digest of the source A1 `manifest.jsonl` bytes.
    pub manifest_sha256: String,
    /// Lowercase SHA-256 hex digest of the declared library context tree.
    pub library_context_sha256: String,
    /// Provider identity for all responses in this batch stream.
    pub provider: ProviderInfo,
}

/// Wire envelope for one JSONL line in `responses.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ResponseWireRecord {
    Response(CandidateCaseResponse),
    End(BatchResponseEnd),
}

/// Validated complete set of candidate responses reconciled against one [`BatchRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchResponseSet {
    /// Candidate responses sorted deterministically by `logical_path`.
    pub responses: Vec<CandidateCaseResponse>,
    /// Verified terminal metadata closing the stream.
    pub end: BatchResponseEnd,
}

/// Summary returned by [`export_reference_responses`] and [`export_reference_responses_with_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchResponseSummary {
    /// Total exported response rows (matching request count).
    pub response_count: usize,
    /// Counts grouped by [`CandidateOutcome::as_str`].
    pub counts_by_outcome: BTreeMap<String, usize>,
}

/// Serialize a validated [`BatchRequest`] as LF-terminated JSONL ending with its terminal `end`
/// record, using default [`ProtocolLimits`].
///
/// # Errors
///
/// Fails closed if validation fails, any serialized line exceeds `max_record_bytes`, or writing
/// fails.
pub fn write_batch_requests<W: Write>(batch: &BatchRequest, writer: W) -> Result<(), String> {
    write_batch_requests_with_limits(batch, writer, &ProtocolLimits::default())
}

/// Serialize a validated [`BatchRequest`] using explicit [`ProtocolLimits`].
///
/// # Errors
///
/// Fails closed if validation fails, any serialized line exceeds `limits.max_record_bytes`, or
/// writing fails.
pub fn write_batch_requests_with_limits<W: Write>(
    batch: &BatchRequest,
    mut writer: W,
    limits: &ProtocolLimits,
) -> Result<(), String> {
    validate_batch_request(batch, limits)?;

    for case in &batch.cases {
        let record = RequestWireRecord::Case(case.clone());
        write_wire_record(&mut writer, &record, limits, &case.logical_path)?;
    }
    let end = RequestWireRecord::End(batch.end.clone());
    write_wire_record(&mut writer, &end, limits, "end")?;
    writer
        .flush()
        .map_err(|error| format!("failed to flush request JSONL stream: {error}"))?;
    Ok(())
}

/// Parse and validate a versioned request JSONL stream using default [`ProtocolLimits`].
///
/// # Errors
///
/// Fails closed on incomplete writes, oversized lines, invalid UTF-8, malformed JSON, unknown or
/// oracle fields, duplicates, missing/trailing terminal records, count mismatch, or digest
/// mismatch.
pub fn read_batch_requests<R: BufRead>(reader: R) -> Result<BatchRequest, String> {
    read_batch_requests_with_limits(reader, &ProtocolLimits::default())
}

/// Parse and validate a versioned request JSONL stream using explicit [`ProtocolLimits`].
///
/// # Errors
///
/// Same failure modes as [`read_batch_requests`].
pub fn read_batch_requests_with_limits<R: BufRead>(
    mut reader: R,
    limits: &ProtocolLimits,
) -> Result<BatchRequest, String> {
    let mut cases = Vec::new();
    let mut end: Option<BatchRequestEnd> = None;
    let mut line_no = 0usize;

    while let Some((line_bytes, had_newline)) =
        read_bounded_line(&mut reader, limits.max_record_bytes)?
    {
        line_no += 1;
        if !had_newline {
            return Err(format!(
                "incomplete request JSONL write at line {line_no}: missing trailing newline"
            ));
        }
        if end.is_some() {
            return Err(format!(
                "unexpected trailing record after terminal 'end' at line {line_no}"
            ));
        }
        let line_text = std::str::from_utf8(&line_bytes)
            .map_err(|error| format!("invalid UTF-8 in request line {line_no}: {error}"))?;
        if line_text.is_empty() {
            return Err(format!(
                "unexpected empty line in request stream at line {line_no}"
            ));
        }
        let raw_value: Value = serde_json::from_str(line_text)
            .map_err(|error| format!("malformed JSON in request line {line_no}: {error}"))?;
        validate_request_wire_value(&raw_value, line_no)?;
        let record: RequestWireRecord = serde_json::from_value(raw_value)
            .map_err(|error| format!("invalid request record at line {line_no}: {error}"))?;
        match record {
            RequestWireRecord::Case(case) => {
                if cases.len() >= limits.max_batch_cases {
                    return Err(format!(
                        "request stream exceeds max_batch_cases {}",
                        limits.max_batch_cases
                    ));
                }
                cases.push(case);
            }
            RequestWireRecord::End(terminal) => {
                end = Some(terminal);
            }
        }
    }

    let terminal =
        end.ok_or_else(|| "request JSONL stream missing terminal 'end' record".to_owned())?;
    let batch = BatchRequest {
        cases,
        end: terminal,
    };
    validate_batch_request(&batch, limits)?;
    Ok(batch)
}

/// Export a clean, oracle-free worker workspace (`inputs/`, `context/`, fresh `output/`, and
/// `requests.jsonl`) for one complete A1 manifest using default [`ProtocolLimits`].
///
/// # Errors
///
/// Fails closed if `workspace_dir` already exists, `suite_root` or `library_home` is invalid,
/// any path or symlink escapes its root, any source file is oversized, invalid UTF-8, or stale
/// (SHA-256 mismatch), or any manifest invariant fails.
pub fn export_batch_workspace(
    entries: &[InventoryEntry],
    suite_root: &Path,
    library_home: &Path,
    workspace_dir: &Path,
    manifest_sha256: &str,
) -> Result<ExportedWorkspace, String> {
    export_batch_workspace_with_limits(
        entries,
        suite_root,
        library_home,
        workspace_dir,
        manifest_sha256,
        &ProtocolLimits::default(),
    )
}

/// Export a clean, oracle-free worker workspace using explicit [`ProtocolLimits`].
///
/// # Errors
///
/// Same failure modes as [`export_batch_workspace`].
pub fn export_batch_workspace_with_limits(
    entries: &[InventoryEntry],
    suite_root: &Path,
    library_home: &Path,
    workspace_dir: &Path,
    manifest_sha256: &str,
    limits: &ProtocolLimits,
) -> Result<ExportedWorkspace, String> {
    if fs::symlink_metadata(workspace_dir).is_ok() {
        return Err(format!(
            "refusing to overwrite existing workspace directory: {}",
            workspace_dir.display()
        ));
    }
    validate_sha256("manifest_sha256", manifest_sha256)?;
    if entries.len() > limits.max_batch_cases {
        return Err(format!(
            "batch case count {} exceeds max_batch_cases {}",
            entries.len(),
            limits.max_batch_cases
        ));
    }

    let cases_root_abs = resolve_contained_cases_root(suite_root)?;
    let library_home_abs = fs::canonicalize(library_home).map_err(|error| {
        format!(
            "cannot resolve library home {}: {error}",
            library_home.display()
        )
    })?;
    if !library_home_abs.is_dir() {
        return Err(format!(
            "library home is not a directory: {}",
            library_home_abs.display()
        ));
    }

    let inputs_dir = workspace_dir.join(INPUTS_SUBDIR);
    let context_dir = workspace_dir.join(CONTEXT_SUBDIR);
    let output_dir = workspace_dir.join(OUTPUT_SUBDIR);
    let requests_path = workspace_dir.join(REQUESTS_FILE);

    fs::create_dir_all(&inputs_dir).map_err(|error| {
        format!(
            "cannot create workspace inputs dir {}: {error}",
            inputs_dir.display()
        )
    })?;
    fs::create_dir_all(&context_dir).map_err(|error| {
        format!(
            "cannot create workspace context dir {}: {error}",
            context_dir.display()
        )
    })?;
    fs::create_dir_all(&output_dir).map_err(|error| {
        format!(
            "cannot create workspace output dir {}: {error}",
            output_dir.display()
        )
    })?;

    let library_context_sha256 = copy_and_hash_tree(&library_home_abs, &context_dir, limits)?;
    if let Some(locale_candidate) = library_home_abs
        .parent()
        .map(|parent| parent.join(LOCALE_SUBDIR))
        && locale_candidate.exists()
    {
        let locale_abs = fs::canonicalize(&locale_candidate).map_err(|error| {
            format!(
                "cannot resolve locale directory {}: {error}",
                locale_candidate.display()
            )
        })?;
        if locale_abs.is_dir() {
            let locale_dir = workspace_dir.join(LOCALE_SUBDIR);
            fs::create_dir_all(&locale_dir).map_err(|error| {
                format!(
                    "cannot create workspace locale dir {}: {error}",
                    locale_dir.display()
                )
            })?;
            let _locale_sha = copy_and_hash_tree(&locale_abs, &locale_dir, limits)?;
        }
    }
    let mut cases = Vec::with_capacity(entries.len());

    for inv in entries {
        if inv.schema != INVENTORY_SCHEMA_VERSION {
            return Err(format!(
                "{}: unexpected inventory schema {} (expected {INVENTORY_SCHEMA_VERSION})",
                inv.path, inv.schema
            ));
        }
        validate_relative_fab_path("relative_input_path", &inv.case_id, limits)?;
        let src_path = resolve_contained_case_file(&cases_root_abs, &inv.case_id)?;
        let raw_bytes = read_bounded_regular_file(&src_path, limits.max_body_bytes, &inv.case_id)?;
        std::str::from_utf8(&raw_bytes)
            .map_err(|error| format!("{}: input is not valid UTF-8: {error}", inv.case_id))?;
        let actual_sha = handroll::sha256_hex(&raw_bytes);
        if actual_sha != inv.input_sha256 {
            return Err(format!(
                "{}: stale input digest (expected {}, got {actual_sha})",
                inv.case_id, inv.input_sha256
            ));
        }

        let dest_path = inputs_dir.join(&inv.case_id);
        if let Some(parent) = dest_path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "cannot create workspace input parent {}: {error}",
                    parent.display()
                )
            })?;
        }
        fs::write(&dest_path, &raw_bytes).map_err(|error| {
            format!(
                "cannot write exported input {}: {error}",
                dest_path.display()
            )
        })?;

        cases.push(BatchCaseRequest {
            schema: PROTOCOL_SCHEMA_VERSION,
            case_id: inv.case_id.clone(),
            logical_path: inv.path.clone(),
            original_sha256: inv.input_sha256.clone(),
            locale: inv.locale.clone(),
            relative_input_path: inv.case_id.clone(),
            library_context_sha256: library_context_sha256.clone(),
            section_roles: SectionRoles::from_inventory(inv),
        });
    }

    validate_case_request_set(&cases, &library_context_sha256, limits)?;
    let batch_digest = compute_batch_digest(&cases);
    let batch = BatchRequest {
        end: BatchRequestEnd {
            schema: PROTOCOL_SCHEMA_VERSION,
            case_count: cases.len(),
            manifest_sha256: manifest_sha256.to_owned(),
            library_context_sha256,
            batch_digest,
        },
        cases,
    };

    let file = File::create(&requests_path).map_err(|error| {
        format!(
            "cannot create workspace requests file {}: {error}",
            requests_path.display()
        )
    })?;
    write_batch_requests_with_limits(&batch, file, limits)?;

    Ok(ExportedWorkspace {
        workspace_dir: workspace_dir.to_path_buf(),
        inputs_dir,
        context_dir,
        output_dir,
        requests_path,
        batch,
    })
}

/// Read and verify one exported original input file from a worker `inputs_root`.
///
/// Rejects path traversal, symlink escapes outside `inputs_root`, non-regular files, oversized
/// files, invalid UTF-8, and stale digests.
///
/// # Errors
///
/// Returns a descriptive error naming the case and violated constraint.
pub fn read_verified_input_bytes(
    inputs_root: &Path,
    request: &BatchCaseRequest,
    limits: &ProtocolLimits,
) -> Result<Vec<u8>, String> {
    validate_case_request(request, limits)?;
    let root_abs = fs::canonicalize(inputs_root).map_err(|error| {
        format!(
            "cannot resolve inputs root {}: {error}",
            inputs_root.display()
        )
    })?;
    let path = resolve_contained_case_file(&root_abs, &request.relative_input_path)?;
    let bytes = read_bounded_regular_file(&path, limits.max_body_bytes, &request.case_id)?;
    std::str::from_utf8(&bytes)
        .map_err(|error| format!("{}: input is not valid UTF-8: {error}", request.case_id))?;
    let actual_sha = handroll::sha256_hex(&bytes);
    if actual_sha != request.original_sha256 {
        return Err(format!(
            "{}: stale input digest (expected {}, got {actual_sha})",
            request.case_id, request.original_sha256
        ));
    }
    Ok(bytes)
}

/// Serialize a validated [`BatchResponseSet`] as LF-terminated JSONL ending with its terminal
/// `end` record, using default [`ProtocolLimits`].
///
/// # Errors
///
/// Fails closed if any response fails validation against `request`, any line exceeds
/// `max_record_bytes`, or writing fails.
pub fn write_batch_responses<W: Write>(
    request: &BatchRequest,
    response_set: &BatchResponseSet,
    writer: W,
) -> Result<(), String> {
    write_batch_responses_with_limits(request, response_set, writer, &ProtocolLimits::default())
}

/// Serialize a validated [`BatchResponseSet`] using explicit [`ProtocolLimits`].
///
/// # Errors
///
/// Same failure modes as [`write_batch_responses`].
pub fn write_batch_responses_with_limits<W: Write>(
    request: &BatchRequest,
    response_set: &BatchResponseSet,
    mut writer: W,
    limits: &ProtocolLimits,
) -> Result<(), String> {
    validate_batch_response_set(request, response_set, limits)?;

    for response in &response_set.responses {
        let record = ResponseWireRecord::Response(response.clone());
        write_wire_record(&mut writer, &record, limits, &response.logical_path)?;
    }
    let end = ResponseWireRecord::End(response_set.end.clone());
    write_wire_record(&mut writer, &end, limits, "end")?;
    writer
        .flush()
        .map_err(|error| format!("failed to flush response JSONL stream: {error}"))?;
    Ok(())
}

/// Parse, validate, and reconcile a candidate response JSONL stream against `request` using
/// default [`ProtocolLimits`].
///
/// Responses may arrive in any order and are returned sorted deterministically by `logical_path`.
///
/// # Errors
///
/// Fails closed on incomplete writes, oversized lines, invalid UTF-8, malformed JSON, unknown or
/// oracle fields, duplicate/extra/missing cases, stale identities/locales/contexts, provider
/// mismatches, missing or trailing terminal records, invalid A6 section flags, forged/substituted
/// outputs, raw section framing passthrough, or invalid body digests.
pub fn read_batch_responses<R: BufRead>(
    request: &BatchRequest,
    reader: R,
) -> Result<BatchResponseSet, String> {
    read_batch_responses_with_limits(request, reader, &ProtocolLimits::default())
}

/// Parse, validate, and reconcile a candidate response JSONL stream using explicit
/// [`ProtocolLimits`].
///
/// # Errors
///
/// Same failure modes as [`read_batch_responses`].
pub fn read_batch_responses_with_limits<R: BufRead>(
    request: &BatchRequest,
    mut reader: R,
    limits: &ProtocolLimits,
) -> Result<BatchResponseSet, String> {
    validate_batch_request(request, limits)?;

    let mut responses = Vec::new();
    let mut end: Option<BatchResponseEnd> = None;
    let mut line_no = 0usize;

    while let Some((line_bytes, had_newline)) =
        read_bounded_line(&mut reader, limits.max_record_bytes)?
    {
        line_no += 1;
        if !had_newline {
            return Err(format!(
                "incomplete response JSONL write at line {line_no}: missing trailing newline"
            ));
        }
        if end.is_some() {
            return Err(format!(
                "unexpected trailing record after terminal 'end' at line {line_no}"
            ));
        }
        let line_text = std::str::from_utf8(&line_bytes)
            .map_err(|error| format!("invalid UTF-8 in response line {line_no}: {error}"))?;
        if line_text.is_empty() {
            return Err(format!(
                "unexpected empty line in response stream at line {line_no}"
            ));
        }
        let raw_value: Value = serde_json::from_str(line_text)
            .map_err(|error| format!("malformed JSON in response line {line_no}: {error}"))?;
        validate_response_wire_value(&raw_value, line_no)?;
        let record: ResponseWireRecord = serde_json::from_value(raw_value)
            .map_err(|error| format!("invalid response record at line {line_no}: {error}"))?;
        match record {
            ResponseWireRecord::Response(response) => {
                if responses.len() >= limits.max_batch_cases {
                    return Err(format!(
                        "response stream exceeds max_batch_cases {}",
                        limits.max_batch_cases
                    ));
                }
                responses.push(response);
            }
            ResponseWireRecord::End(terminal) => {
                end = Some(terminal);
            }
        }
    }

    let terminal =
        end.ok_or_else(|| "response JSONL stream missing terminal 'end' record".to_owned())?;
    let mut response_set = BatchResponseSet {
        responses,
        end: terminal,
    };
    validate_batch_response_set(request, &response_set, limits)?;
    response_set
        .responses
        .sort_by(|left, right| left.logical_path.cmp(&right.logical_path));
    Ok(response_set)
}

/// Export independent A6 Rust reference [`BaselineResultRow`] results in the exact same JSONL
/// response transport for the control, using default [`ProtocolLimits`].
///
/// Reads raw emitted bodies directly from `snapshot_dir` content-addressed blobs and strips all
/// expected/oracle/reconstructed/canonical/judged data.
///
/// # Errors
///
/// Fails closed if `baseline_rows` do not match `request` 1-to-1, any blob escapes `snapshot_dir`
/// or fails hash/size verification, or any exported response fails protocol validation.
pub fn export_reference_responses<W: Write>(
    request: &BatchRequest,
    baseline_rows: &[BaselineResultRow],
    snapshot_dir: &Path,
    provider: &ProviderInfo,
    writer: W,
) -> Result<BatchResponseSummary, String> {
    export_reference_responses_with_limits(
        request,
        baseline_rows,
        snapshot_dir,
        provider,
        writer,
        &ProtocolLimits::default(),
    )
}

/// Export independent A6 Rust reference [`BaselineResultRow`] results using explicit
/// [`ProtocolLimits`].
///
/// # Errors
///
/// Same failure modes as [`export_reference_responses`].
pub fn export_reference_responses_with_limits<W: Write>(
    request: &BatchRequest,
    baseline_rows: &[BaselineResultRow],
    snapshot_dir: &Path,
    provider: &ProviderInfo,
    writer: W,
    limits: &ProtocolLimits,
) -> Result<BatchResponseSummary, String> {
    validate_batch_request(request, limits)?;
    validate_provider_info(provider, limits)?;
    let snapshot_abs = fs::canonicalize(snapshot_dir).map_err(|error| {
        format!(
            "cannot resolve snapshot directory {}: {error}",
            snapshot_dir.display()
        )
    })?;
    if !snapshot_abs.is_dir() {
        return Err(format!(
            "snapshot path is not a directory: {}",
            snapshot_abs.display()
        ));
    }

    let mut rows_by_id: BTreeMap<&str, &BaselineResultRow> = BTreeMap::new();
    for row in baseline_rows {
        if rows_by_id.insert(row.case_id.as_str(), row).is_some() {
            return Err(format!(
                "duplicate baseline row case_id during control export: {}",
                row.case_id
            ));
        }
    }

    let mut responses = Vec::with_capacity(request.cases.len());
    let mut counts_by_outcome = BTreeMap::new();

    for case in &request.cases {
        let Some(row) = rows_by_id.remove(case.case_id.as_str()) else {
            return Err(format!(
                "missing baseline row for requested case_id: {}",
                case.case_id
            ));
        };
        if row.path != case.logical_path
            || row.input_sha256 != case.original_sha256
            || row.locale != case.locale
            || row.has_program != case.section_roles.has_program
            || row.has_test_section != case.section_roles.has_test_section
            || row.test_only != case.section_roles.test_only
        {
            return Err(format!(
                "{}: baseline row does not match requested case identity or section roles",
                case.case_id
            ));
        }
        let response = build_reference_response(case, row, &snapshot_abs, provider, limits)?;
        *counts_by_outcome
            .entry(response.outcome.as_str().to_owned())
            .or_insert(0) += 1;
        responses.push(response);
    }

    if let Some((extra_id, _)) = rows_by_id.iter().next() {
        return Err(format!(
            "unexpected extra baseline row not in request batch: {extra_id}"
        ));
    }

    let response_set = BatchResponseSet {
        end: BatchResponseEnd {
            schema: PROTOCOL_SCHEMA_VERSION,
            response_count: responses.len(),
            manifest_sha256: request.end.manifest_sha256.clone(),
            library_context_sha256: request.end.library_context_sha256.clone(),
            provider: provider.clone(),
        },
        responses,
    };
    write_batch_responses_with_limits(request, &response_set, writer, limits)?;

    Ok(BatchResponseSummary {
        response_count: response_set.responses.len(),
        counts_by_outcome,
    })
}

/// Compute the deterministic, order-independent SHA-256 digest over a slice of case requests.
#[must_use]
pub fn compute_batch_digest(cases: &[BatchCaseRequest]) -> String {
    let mut ordered: Vec<&BatchCaseRequest> = cases.iter().collect();
    ordered.sort_by(|left, right| {
        left.logical_path
            .cmp(&right.logical_path)
            .then_with(|| left.case_id.cmp(&right.case_id))
    });
    let mut buf = String::new();
    for case in ordered {
        buf.push_str(&case.case_id);
        buf.push('\0');
        buf.push_str(&case.logical_path);
        buf.push('\0');
        buf.push_str(&case.original_sha256);
        buf.push('\0');
        buf.push_str(&case.locale);
        buf.push('\0');
        buf.push_str(&case.relative_input_path);
        buf.push('\0');
        buf.push_str(&case.library_context_sha256);
        buf.push('\0');
        buf.push(if case.section_roles.has_program {
            '1'
        } else {
            '0'
        });
        buf.push(if case.section_roles.has_test_section {
            '1'
        } else {
            '0'
        });
        buf.push(if case.section_roles.test_only {
            '1'
        } else {
            '0'
        });
        buf.push('\n');
    }
    handroll::sha256_hex(buf.as_bytes())
}

fn build_reference_response(
    case: &BatchCaseRequest,
    row: &BaselineResultRow,
    snapshot_abs: &Path,
    provider: &ProviderInfo,
    limits: &ProtocolLimits,
) -> Result<CandidateCaseResponse, String> {
    let has_error_in_source = row
        .judged
        .source_diagnostics
        .iter()
        .any(|diag| diag.severity == "error");
    let has_error_in_post = row
        .judged
        .post_source_diagnostics
        .iter()
        .any(|diag| diag.severity == "error");
    let program_ok = !case.section_roles.has_program
        || (row.program_flags.is_some_and(SectionEmitFlags::all_passed)
            && row.raw_program.is_some());
    let test_ok = !case.section_roles.has_test_section
        || (row.test_flags.is_some_and(SectionEmitFlags::all_passed) && row.raw_test.is_some());
    let has_any_section = case.section_roles.has_program || case.section_roles.has_test_section;
    let genuinely_emitted =
        has_any_section && program_ok && test_ok && !has_error_in_source && !has_error_in_post;

    let provenance = ResponseProvenance {
        library_context_sha256: case.library_context_sha256.clone(),
        effective_locale: case.locale.clone(),
        generator_substituted: false,
        lane: Some("rust_reference_control".to_owned()),
    };

    if genuinely_emitted {
        let raw_program = match row.raw_program.as_ref() {
            Some(blob_ref) => Some(read_verified_blob_body(
                snapshot_abs,
                blob_ref,
                limits,
                &case.case_id,
            )?),
            None => None,
        };
        let raw_test = match row.raw_test.as_ref() {
            Some(blob_ref) => Some(read_verified_blob_body(
                snapshot_abs,
                blob_ref,
                limits,
                &case.case_id,
            )?),
            None => None,
        };
        return Ok(CandidateCaseResponse {
            schema: PROTOCOL_SCHEMA_VERSION,
            case_id: case.case_id.clone(),
            logical_path: case.logical_path.clone(),
            original_sha256: case.original_sha256.clone(),
            locale: case.locale.clone(),
            provider: provider.clone(),
            provenance,
            outcome: CandidateOutcome::Emitted,
            stage: CandidateStage::Complete,
            program_flags: row.program_flags,
            test_flags: row.test_flags,
            raw_program,
            raw_test,
            source_diagnostics: row.judged.source_diagnostics.clone(),
            post_source_diagnostics: row.judged.post_source_diagnostics.clone(),
            reason: None,
        });
    }

    let stage = candidate_stage_from_reference(row.judged.reference_stage);
    if has_error_in_source
        && matches!(
            stage,
            CandidateStage::Prepare | CandidateStage::SourceAnalysis
        )
    {
        return Ok(CandidateCaseResponse {
            schema: PROTOCOL_SCHEMA_VERSION,
            case_id: case.case_id.clone(),
            logical_path: case.logical_path.clone(),
            original_sha256: case.original_sha256.clone(),
            locale: case.locale.clone(),
            provider: provider.clone(),
            provenance,
            outcome: CandidateOutcome::SourceError,
            stage,
            program_flags: row.program_flags,
            test_flags: row.test_flags,
            raw_program: None,
            raw_test: None,
            source_diagnostics: row.judged.source_diagnostics.clone(),
            post_source_diagnostics: Vec::new(),
            reason: None,
        });
    }

    let unsupported = !has_any_section
        || matches!(
            row.judged.normalization_status,
            Some(NormalizationStatus::HeaderOnly | NormalizationStatus::UnsupportedDocument)
        );
    let (outcome, reason) = if unsupported {
        (
            CandidateOutcome::Unsupported,
            format!("unsupported input document at stage {}", stage.as_str()),
        )
    } else if matches!(
        row.judged.reference_status,
        ReferenceStatus::Failed | ReferenceStatus::TestOnlyDeferred | ReferenceStatus::Emitted
    ) {
        (
            CandidateOutcome::Failed,
            format!("reference control did not emit at stage {}", stage.as_str()),
        )
    } else {
        (
            CandidateOutcome::Failed,
            format!("reference control failed at stage {}", stage.as_str()),
        )
    };
    let safe_stage = if stage == CandidateStage::Complete {
        CandidateStage::Prepare
    } else {
        stage
    };

    Ok(CandidateCaseResponse {
        schema: PROTOCOL_SCHEMA_VERSION,
        case_id: case.case_id.clone(),
        logical_path: case.logical_path.clone(),
        original_sha256: case.original_sha256.clone(),
        locale: case.locale.clone(),
        provider: provider.clone(),
        provenance,
        outcome,
        stage: safe_stage,
        program_flags: row.program_flags,
        test_flags: row.test_flags,
        raw_program: None,
        raw_test: None,
        source_diagnostics: row.judged.source_diagnostics.clone(),
        post_source_diagnostics: row.judged.post_source_diagnostics.clone(),
        reason: Some(reason),
    })
}

const fn candidate_stage_from_reference(stage: ReferenceStage) -> CandidateStage {
    match stage {
        ReferenceStage::Prepare | ReferenceStage::TestOnly => CandidateStage::Prepare,
        ReferenceStage::SourceAnalysis => CandidateStage::SourceAnalysis,
        ReferenceStage::Emit => CandidateStage::Emit,
        ReferenceStage::CommentPreserve => CandidateStage::CommentPreserve,
        ReferenceStage::Revalidate => CandidateStage::Revalidate,
        ReferenceStage::Complete => CandidateStage::Complete,
        ReferenceStage::Io => CandidateStage::Io,
    }
}

fn validate_batch_request(batch: &BatchRequest, limits: &ProtocolLimits) -> Result<(), String> {
    if batch.end.schema != PROTOCOL_SCHEMA_VERSION {
        return Err(format!(
            "request terminal schema mismatch: got {}, expected {PROTOCOL_SCHEMA_VERSION}",
            batch.end.schema
        ));
    }
    validate_sha256("manifest_sha256", &batch.end.manifest_sha256)?;
    validate_sha256("library_context_sha256", &batch.end.library_context_sha256)?;
    validate_sha256("batch_digest", &batch.end.batch_digest)?;
    if batch.cases.len() > limits.max_batch_cases {
        return Err(format!(
            "batch case count {} exceeds max_batch_cases {}",
            batch.cases.len(),
            limits.max_batch_cases
        ));
    }
    if batch.end.case_count != batch.cases.len() {
        return Err(format!(
            "request terminal case_count mismatch: terminal={}, actual={}",
            batch.end.case_count,
            batch.cases.len()
        ));
    }
    validate_case_request_set(&batch.cases, &batch.end.library_context_sha256, limits)?;
    let expected_digest = compute_batch_digest(&batch.cases);
    if batch.end.batch_digest != expected_digest {
        return Err(format!(
            "request batch_digest mismatch: terminal={}, computed={expected_digest}",
            batch.end.batch_digest
        ));
    }
    Ok(())
}

fn validate_case_request_set(
    cases: &[BatchCaseRequest],
    expected_context_sha: &str,
    limits: &ProtocolLimits,
) -> Result<(), String> {
    let mut seen_ids = BTreeSet::new();
    let mut seen_paths = BTreeSet::new();
    let mut seen_inputs = BTreeSet::new();
    for case in cases {
        validate_case_request(case, limits)?;
        if case.library_context_sha256 != expected_context_sha {
            return Err(format!(
                "{}: library_context_sha256 mismatch against batch terminal",
                case.case_id
            ));
        }
        if !seen_ids.insert(case.case_id.as_str()) {
            return Err(format!(
                "duplicate case_id in request batch: {}",
                case.case_id
            ));
        }
        if !seen_paths.insert(case.logical_path.as_str()) {
            return Err(format!(
                "duplicate logical_path in request batch: {}",
                case.logical_path
            ));
        }
        if !seen_inputs.insert(case.relative_input_path.as_str()) {
            return Err(format!(
                "duplicate relative_input_path in request batch: {}",
                case.relative_input_path
            ));
        }
    }
    Ok(())
}

fn validate_case_request(case: &BatchCaseRequest, limits: &ProtocolLimits) -> Result<(), String> {
    if case.schema != PROTOCOL_SCHEMA_VERSION {
        return Err(format!(
            "{}: request schema mismatch {} (expected {PROTOCOL_SCHEMA_VERSION})",
            case.case_id, case.schema
        ));
    }
    validate_relative_fab_path("case_id", &case.case_id, limits)?;
    validate_relative_fab_path("logical_path", &case.logical_path, limits)?;
    validate_relative_fab_path("relative_input_path", &case.relative_input_path, limits)?;
    validate_sha256("original_sha256", &case.original_sha256)?;
    validate_sha256("library_context_sha256", &case.library_context_sha256)?;
    validate_locale(&case.locale, limits)?;
    let expected_test_only = !case.section_roles.has_program && case.section_roles.has_test_section;
    if case.section_roles.test_only != expected_test_only {
        return Err(format!(
            "{}: inconsistent section_roles (has_program={}, has_test_section={}, test_only={})",
            case.case_id,
            case.section_roles.has_program,
            case.section_roles.has_test_section,
            case.section_roles.test_only
        ));
    }
    Ok(())
}

fn validate_batch_response_set(
    request: &BatchRequest,
    response_set: &BatchResponseSet,
    limits: &ProtocolLimits,
) -> Result<(), String> {
    validate_batch_request(request, limits)?;
    if response_set.end.schema != PROTOCOL_SCHEMA_VERSION {
        return Err(format!(
            "response terminal schema mismatch: got {}, expected {PROTOCOL_SCHEMA_VERSION}",
            response_set.end.schema
        ));
    }
    validate_sha256("manifest_sha256", &response_set.end.manifest_sha256)?;
    validate_sha256(
        "library_context_sha256",
        &response_set.end.library_context_sha256,
    )?;
    validate_provider_info(&response_set.end.provider, limits)?;
    if response_set.end.manifest_sha256 != request.end.manifest_sha256 {
        return Err(format!(
            "response manifest_sha256 mismatch: got {}, expected {}",
            response_set.end.manifest_sha256, request.end.manifest_sha256
        ));
    }
    if response_set.end.library_context_sha256 != request.end.library_context_sha256 {
        return Err(format!(
            "response library_context_sha256 mismatch: got {}, expected {}",
            response_set.end.library_context_sha256, request.end.library_context_sha256
        ));
    }
    if response_set.end.response_count != response_set.responses.len() {
        return Err(format!(
            "response terminal response_count mismatch: terminal={}, actual={}",
            response_set.end.response_count,
            response_set.responses.len()
        ));
    }

    let mut expected_by_id: BTreeMap<&str, &BatchCaseRequest> = BTreeMap::new();
    for case in &request.cases {
        expected_by_id.insert(case.case_id.as_str(), case);
    }

    let mut seen_ids = BTreeSet::new();
    let mut seen_paths = BTreeSet::new();
    for response in &response_set.responses {
        if !seen_ids.insert(response.case_id.as_str()) {
            return Err(format!(
                "duplicate case_id in response batch: {}",
                response.case_id
            ));
        }
        if !seen_paths.insert(response.logical_path.as_str()) {
            return Err(format!(
                "duplicate logical_path in response batch: {}",
                response.logical_path
            ));
        }
        let Some(case) = expected_by_id.remove(response.case_id.as_str()) else {
            return Err(format!(
                "unexpected extra response case_id not in manifest: {}",
                response.case_id
            ));
        };
        validate_response_against_request(case, response, &response_set.end.provider, limits)?;
    }

    if let Some((missing_id, _)) = expected_by_id.iter().next() {
        return Err(format!(
            "missing response for requested case_id: {missing_id}"
        ));
    }
    Ok(())
}

fn validate_response_against_request(
    case: &BatchCaseRequest,
    response: &CandidateCaseResponse,
    batch_provider: &ProviderInfo,
    limits: &ProtocolLimits,
) -> Result<(), String> {
    if response.schema != PROTOCOL_SCHEMA_VERSION {
        return Err(format!(
            "{}: response schema mismatch {} (expected {PROTOCOL_SCHEMA_VERSION})",
            response.case_id, response.schema
        ));
    }
    if response.logical_path != case.logical_path {
        return Err(format!(
            "{}: response logical_path mismatch (expected {}, got {})",
            response.case_id, case.logical_path, response.logical_path
        ));
    }
    if response.original_sha256 != case.original_sha256 {
        return Err(format!(
            "{}: stale response original_sha256 (expected {}, got {})",
            response.case_id, case.original_sha256, response.original_sha256
        ));
    }
    if response.locale != case.locale {
        return Err(format!(
            "{}: response locale mismatch (expected {}, got {})",
            response.case_id, case.locale, response.locale
        ));
    }
    validate_provider_info(&response.provider, limits)?;
    if response.provider != *batch_provider {
        return Err(format!(
            "{}: response provider does not match batch terminal provider",
            response.case_id
        ));
    }
    if response.provenance.library_context_sha256 != case.library_context_sha256 {
        return Err(format!(
            "{}: stale response library_context_sha256 (expected {}, got {})",
            response.case_id,
            case.library_context_sha256,
            response.provenance.library_context_sha256
        ));
    }
    if response.provenance.effective_locale != case.locale {
        return Err(format!(
            "{}: response effective_locale mismatch (expected {}, got {})",
            response.case_id, case.locale, response.provenance.effective_locale
        ));
    }
    if let Some(lane) = response.provenance.lane.as_deref() {
        validate_metadata_string("provenance.lane", lane, limits)?;
        if looks_like_absolute_path(lane) {
            return Err(format!(
                "{}: provenance.lane must not contain an absolute path",
                response.case_id
            ));
        }
    }
    if let Some(reason) = response.reason.as_deref() {
        validate_metadata_string("reason", reason, limits)?;
    }

    let total_diags = response
        .source_diagnostics
        .len()
        .saturating_add(response.post_source_diagnostics.len());
    if total_diags > limits.max_diagnostics_per_case {
        return Err(format!(
            "{}: diagnostic count {total_diags} exceeds max_diagnostics_per_case {}",
            response.case_id, limits.max_diagnostics_per_case
        ));
    }
    for diag in response
        .source_diagnostics
        .iter()
        .chain(response.post_source_diagnostics.iter())
    {
        validate_recorded_diagnostic(diag, limits, &response.case_id)?;
    }

    if !case.section_roles.has_program
        && (response.raw_program.is_some() || response.program_flags.is_some())
    {
        return Err(format!(
            "{}: non-program case must not carry raw_program or program_flags",
            response.case_id
        ));
    }
    if !case.section_roles.has_test_section
        && (response.raw_test.is_some() || response.test_flags.is_some())
    {
        return Err(format!(
            "{}: case without test section must not carry raw_test or test_flags",
            response.case_id
        ));
    }

    let has_source_error = response
        .source_diagnostics
        .iter()
        .any(|diag| diag.severity == "error");
    let has_post_error = response
        .post_source_diagnostics
        .iter()
        .any(|diag| diag.severity == "error");

    match response.outcome {
        CandidateOutcome::Emitted => {
            if response.stage != CandidateStage::Complete {
                return Err(format!(
                    "{}: emitted response must have stage complete, got {}",
                    response.case_id,
                    response.stage.as_str()
                ));
            }
            if response.provenance.generator_substituted {
                return Err(format!(
                    "{}: emitted response must not have generator_substituted=true",
                    response.case_id
                ));
            }
            if has_source_error || has_post_error {
                return Err(format!(
                    "{}: emitted response must not contain error diagnostics",
                    response.case_id
                ));
            }
            if response.reason.is_some() {
                return Err(format!(
                    "{}: emitted response must not carry a failure reason",
                    response.case_id
                ));
            }
            if !case.section_roles.has_program && !case.section_roles.has_test_section {
                return Err(format!(
                    "{}: emitted response requires at least one Faber section",
                    response.case_id
                ));
            }
            if case.section_roles.has_program {
                let flags = response.program_flags.ok_or_else(|| {
                    format!(
                        "{}: emitted program response missing program_flags",
                        response.case_id
                    )
                })?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: emitted program response has incomplete program_flags",
                        response.case_id
                    ));
                }
                let raw = response.raw_program.as_ref().ok_or_else(|| {
                    format!(
                        "{}: emitted program response missing raw_program",
                        response.case_id
                    )
                })?;
                validate_raw_section_body("raw_program", raw, limits, &response.case_id)?;
            }
            if case.section_roles.has_test_section {
                let flags = response.test_flags.ok_or_else(|| {
                    format!(
                        "{}: emitted test response missing test_flags",
                        response.case_id
                    )
                })?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: emitted test response has incomplete test_flags",
                        response.case_id
                    ));
                }
                let raw = response.raw_test.as_ref().ok_or_else(|| {
                    format!(
                        "{}: emitted test response missing raw_test",
                        response.case_id
                    )
                })?;
                validate_raw_section_body("raw_test", raw, limits, &response.case_id)?;
            }
        }
        CandidateOutcome::SourceError => {
            if !matches!(
                response.stage,
                CandidateStage::Prepare | CandidateStage::SourceAnalysis
            ) {
                return Err(format!(
                    "{}: source_error response must have stage prepare or source_analysis, got {}",
                    response.case_id,
                    response.stage.as_str()
                ));
            }
            if response.raw_program.is_some() || response.raw_test.is_some() {
                return Err(format!(
                    "{}: source_error response must not carry raw emitted bodies",
                    response.case_id
                ));
            }
            if !has_source_error {
                return Err(format!(
                    "{}: source_error response must contain at least one source error diagnostic",
                    response.case_id
                ));
            }
            if !response.post_source_diagnostics.is_empty() {
                return Err(format!(
                    "{}: source_error response must not carry post_source_diagnostics",
                    response.case_id
                ));
            }
            let program_ok = !case.section_roles.has_program
                || response
                    .program_flags
                    .is_some_and(SectionEmitFlags::all_passed);
            let test_ok = !case.section_roles.has_test_section
                || response
                    .test_flags
                    .is_some_and(SectionEmitFlags::all_passed);
            let has_required_section =
                case.section_roles.has_program || case.section_roles.has_test_section;
            let all_supplied_flags_passed = has_required_section && program_ok && test_ok;
            if all_supplied_flags_passed {
                return Err(format!(
                    "{}: source_error response must not claim all section flags passed",
                    response.case_id
                ));
            }
        }
        CandidateOutcome::Unsupported => {
            if response.stage == CandidateStage::Complete {
                return Err(format!(
                    "{}: unsupported response must not have stage complete",
                    response.case_id
                ));
            }
            if response.raw_program.is_some() || response.raw_test.is_some() {
                return Err(format!(
                    "{}: unsupported response must not carry raw emitted bodies",
                    response.case_id
                ));
            }
            if response.reason.is_none() {
                return Err(format!(
                    "{}: unsupported response must carry a reason",
                    response.case_id
                ));
            }
        }
        CandidateOutcome::Failed => {
            if response.stage == CandidateStage::Complete {
                return Err(format!(
                    "{}: failed response must not have stage complete",
                    response.case_id
                ));
            }
            if response.raw_program.is_some() || response.raw_test.is_some() {
                return Err(format!(
                    "{}: failed response must not carry raw emitted bodies",
                    response.case_id
                ));
            }
            if response.reason.is_none() && !has_source_error && !has_post_error {
                return Err(format!(
                    "{}: failed response must carry a reason or an error diagnostic",
                    response.case_id
                ));
            }
        }
    }

    Ok(())
}

fn validate_raw_section_body(
    field: &str,
    raw: &RawSectionBody,
    limits: &ProtocolLimits,
    case_id: &str,
) -> Result<(), String> {
    if raw.body.len() > limits.max_body_bytes {
        return Err(format!(
            "{case_id}: {field} byte length {} exceeds max_body_bytes {}",
            raw.body.len(),
            limits.max_body_bytes
        ));
    }
    if raw.bytes != raw.body.len() {
        return Err(format!(
            "{case_id}: {field} bytes {} does not match actual UTF-8 length {}",
            raw.bytes,
            raw.body.len()
        ));
    }
    validate_sha256(&format!("{field}.sha256"), &raw.sha256)?;
    let actual_sha = handroll::sha256_hex(raw.body.as_bytes());
    if actual_sha != raw.sha256 {
        return Err(format!(
            "{case_id}: {field} sha256 mismatch (recorded {}, computed {actual_sha})",
            raw.sha256
        ));
    }
    // Reject unpeeled full-document passthrough carrying section framing headers.
    if raw.body.trim_start().starts_with("+++ ") {
        return Err(format!(
            "{case_id}: {field} must be a raw section body, not a framed document starting with '+++ '"
        ));
    }
    Ok(())
}

fn validate_provider_info(provider: &ProviderInfo, limits: &ProtocolLimits) -> Result<(), String> {
    validate_metadata_string("provider.name", &provider.name, limits)?;
    validate_metadata_string("provider.version", &provider.version, limits)?;
    validate_metadata_string("provider.revision", &provider.revision, limits)?;
    if let Some(sha) = provider.binary_sha256.as_deref() {
        validate_sha256("provider.binary_sha256", sha)?;
    }
    Ok(())
}

fn validate_recorded_diagnostic(
    diag: &RecordedDiagnostic,
    limits: &ProtocolLimits,
    case_id: &str,
) -> Result<(), String> {
    if !matches!(diag.severity.as_str(), "error" | "warning" | "info") {
        return Err(format!(
            "{case_id}: invalid diagnostic severity '{}'",
            diag.severity
        ));
    }
    if diag.phase.is_empty()
        || diag.phase.len() > 64
        || !diag
            .phase
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(format!(
            "{case_id}: invalid diagnostic phase '{}'",
            diag.phase
        ));
    }
    if let Some(code) = diag.code.as_deref() {
        validate_metadata_string("diagnostic.code", code, limits)?;
    }
    if let Some(id) = diag.diagnostic_id.as_deref() {
        validate_metadata_string("diagnostic.diagnostic_id", id, limits)?;
    }
    if let Some(issue) = diag.issue.as_deref() {
        validate_metadata_string("diagnostic.issue", issue, limits)?;
    }
    for arg in &diag.args {
        validate_metadata_string("diagnostic.arg.name", &arg.name, limits)?;
        if arg.value.len() > limits.max_field_bytes {
            return Err(format!(
                "{case_id}: diagnostic arg '{}' value length {} exceeds max_field_bytes {}",
                arg.name,
                arg.value.len(),
                limits.max_field_bytes
            ));
        }
    }
    if let Some(span) = diag.span
        && span.start > span.end
    {
        return Err(format!(
            "{case_id}: invalid diagnostic span {}..{}",
            span.start, span.end
        ));
    }
    Ok(())
}

fn validate_request_wire_value(value: &Value, line_no: usize) -> Result<(), String> {
    let obj = value
        .as_object()
        .ok_or_else(|| format!("request line {line_no} must be a JSON object"))?;
    let kind = obj
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("request line {line_no} missing string 'kind' discriminator"))?;
    match kind {
        "case" => {
            reject_unknown_keys(
                obj,
                &[
                    "kind",
                    "schema",
                    "case_id",
                    "logical_path",
                    "original_sha256",
                    "locale",
                    "relative_input_path",
                    "library_context_sha256",
                    "section_roles",
                ],
                &format!("request line {line_no}"),
            )?;
            let roles = obj
                .get("section_roles")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("request line {line_no} missing object 'section_roles'"))?;
            reject_unknown_keys(
                roles,
                &["has_program", "has_test_section", "test_only"],
                &format!("request line {line_no}.section_roles"),
            )?;
            Ok(())
        }
        "end" => reject_unknown_keys(
            obj,
            &[
                "kind",
                "schema",
                "case_count",
                "manifest_sha256",
                "library_context_sha256",
                "batch_digest",
            ],
            &format!("request line {line_no}"),
        ),
        other => Err(format!("request line {line_no} has unknown kind '{other}'")),
    }
}

fn validate_response_wire_value(value: &Value, line_no: usize) -> Result<(), String> {
    let obj = value
        .as_object()
        .ok_or_else(|| format!("response line {line_no} must be a JSON object"))?;
    let kind = obj
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("response line {line_no} missing string 'kind' discriminator"))?;
    let label = format!("response line {line_no}");
    match kind {
        "response" => {
            reject_unknown_keys(
                obj,
                &[
                    "kind",
                    "schema",
                    "case_id",
                    "logical_path",
                    "original_sha256",
                    "locale",
                    "provider",
                    "provenance",
                    "outcome",
                    "stage",
                    "program_flags",
                    "test_flags",
                    "raw_program",
                    "raw_test",
                    "source_diagnostics",
                    "post_source_diagnostics",
                    "reason",
                ],
                &label,
            )?;
            if let Some(provider) = obj.get("provider").and_then(Value::as_object) {
                reject_unknown_keys(
                    provider,
                    &["name", "version", "revision", "binary_sha256"],
                    &format!("{label}.provider"),
                )?;
            }
            if let Some(prov) = obj.get("provenance").and_then(Value::as_object) {
                reject_unknown_keys(
                    prov,
                    &[
                        "library_context_sha256",
                        "effective_locale",
                        "generator_substituted",
                        "lane",
                    ],
                    &format!("{label}.provenance"),
                )?;
            }
            for flag_field in ["program_flags", "test_flags"] {
                if let Some(flags) = obj.get(flag_field).and_then(Value::as_object) {
                    reject_unknown_keys(
                        flags,
                        &[
                            "analysis_ran",
                            "generator_invoked",
                            "reanalysis_ran",
                            "reanalysis_passed",
                        ],
                        &format!("{label}.{flag_field}"),
                    )?;
                }
            }
            for body_field in ["raw_program", "raw_test"] {
                if let Some(raw) = obj.get(body_field).and_then(Value::as_object) {
                    reject_unknown_keys(
                        raw,
                        &["body", "sha256", "bytes"],
                        &format!("{label}.{body_field}"),
                    )?;
                }
            }
            for diag_field in ["source_diagnostics", "post_source_diagnostics"] {
                if let Some(items) = obj.get(diag_field).and_then(Value::as_array) {
                    for (idx, item) in items.iter().enumerate() {
                        validate_diagnostic_value(item, &format!("{label}.{diag_field}[{idx}]"))?;
                    }
                }
            }
            Ok(())
        }
        "end" => {
            reject_unknown_keys(
                obj,
                &[
                    "kind",
                    "schema",
                    "response_count",
                    "manifest_sha256",
                    "library_context_sha256",
                    "provider",
                ],
                &label,
            )?;
            if let Some(provider) = obj.get("provider").and_then(Value::as_object) {
                reject_unknown_keys(
                    provider,
                    &["name", "version", "revision", "binary_sha256"],
                    &format!("{label}.provider"),
                )?;
            }
            Ok(())
        }
        other => Err(format!(
            "response line {line_no} has unknown kind '{other}'"
        )),
    }
}

fn validate_diagnostic_value(value: &Value, label: &str) -> Result<(), String> {
    let obj = value
        .as_object()
        .ok_or_else(|| format!("{label} must be a JSON object"))?;
    reject_unknown_keys(
        obj,
        &[
            "severity",
            "phase",
            "code",
            "diagnostic_id",
            "issue",
            "args",
            "span",
            "line",
        ],
        label,
    )?;
    if let Some(args) = obj.get("args").and_then(Value::as_array) {
        for (idx, arg) in args.iter().enumerate() {
            let arg_obj = arg
                .as_object()
                .ok_or_else(|| format!("{label}.args[{idx}] must be a JSON object"))?;
            reject_unknown_keys(arg_obj, &["name", "value"], &format!("{label}.args[{idx}]"))?;
        }
    }
    if let Some(span) = obj.get("span").and_then(Value::as_object) {
        reject_unknown_keys(span, &["start", "end"], &format!("{label}.span"))?;
    }
    Ok(())
}

fn reject_unknown_keys(
    obj: &Map<String, Value>,
    allowed: &[&str],
    label: &str,
) -> Result<(), String> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "{label} contains unexpected or forbidden field '{key}'"
            ));
        }
    }
    Ok(())
}

fn write_wire_record<W: Write, T: Serialize>(
    writer: &mut W,
    record: &T,
    limits: &ProtocolLimits,
    label: &str,
) -> Result<(), String> {
    let bytes = serde_json::to_vec(record)
        .map_err(|error| format!("failed to serialize protocol record {label}: {error}"))?;
    if bytes.len() + 1 > limits.max_record_bytes {
        return Err(format!(
            "protocol record {label} size {} exceeds max_record_bytes {}",
            bytes.len() + 1,
            limits.max_record_bytes
        ));
    }
    writer
        .write_all(&bytes)
        .map_err(|error| format!("failed to write protocol record {label}: {error}"))?;
    writer
        .write_all(b"\n")
        .map_err(|error| format!("failed to write record newline for {label}: {error}"))?;
    Ok(())
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<(Vec<u8>, bool)>, String> {
    let mut out = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|error| format!("failed reading JSONL stream: {error}"))?;
        if available.is_empty() {
            if out.is_empty() {
                return Ok(None);
            }
            return Ok(Some((out, false)));
        }
        if let Some(pos) = available.iter().position(|&byte| byte == b'\n') {
            if out.len() + pos + 1 > max_bytes {
                return Err(format!("JSONL record exceeds max_record_bytes {max_bytes}"));
            }
            out.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            if out.contains(&b'\r') {
                return Err("JSONL record must use LF line endings without CR bytes".to_owned());
            }
            return Ok(Some((out, true)));
        }
        let chunk_len = available.len();
        if out.len() + chunk_len > max_bytes {
            return Err(format!("JSONL record exceeds max_record_bytes {max_bytes}"));
        }
        out.extend_from_slice(available);
        reader.consume(chunk_len);
    }
}

fn validate_sha256(field: &str, value: &str) -> Result<(), String> {
    if !is_sha256_hex(value) {
        return Err(format!(
            "{field} must be a 64-character lowercase SHA-256 hex digest, got '{value}'"
        ));
    }
    Ok(())
}

fn validate_locale(locale: &str, limits: &ProtocolLimits) -> Result<(), String> {
    validate_metadata_string("locale", locale, limits)?;
    if !locale.bytes().all(|byte| {
        byte.is_ascii_alphabetic() || byte.is_ascii_digit() || byte == b'-' || byte == b'_'
    }) {
        return Err(format!("invalid locale identifier '{locale}'"));
    }
    Ok(())
}

fn validate_metadata_string(
    field: &str,
    value: &str,
    limits: &ProtocolLimits,
) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{field} must not be empty"));
    }
    if value.len() > limits.max_field_bytes {
        return Err(format!(
            "{field} length {} exceeds max_field_bytes {}",
            value.len(),
            limits.max_field_bytes
        ));
    }
    if value.bytes().any(|byte| byte < 0x20 || byte == 0x7f) {
        return Err(format!("{field} must not contain control characters"));
    }
    Ok(())
}

fn validate_relative_fab_path(
    field: &str,
    value: &str,
    limits: &ProtocolLimits,
) -> Result<(), String> {
    if value.is_empty() {
        return Err(format!("{field} must not be empty"));
    }
    if value.len() > limits.max_path_bytes {
        return Err(format!(
            "{field} length {} exceeds max_path_bytes {}",
            value.len(),
            limits.max_path_bytes
        ));
    }
    if value.starts_with('/')
        || value.ends_with('/')
        || value.contains('\\')
        || value.contains('\0')
    {
        return Err(format!(
            "{field} must be a clean slash-separated relative path: '{value}'"
        ));
    }
    if looks_like_windows_drive(value) {
        return Err(format!(
            "{field} must not contain a drive prefix: '{value}'"
        ));
    }
    for segment in value.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!(
                "{field} contains disallowed path segment: '{value}'"
            ));
        }
    }
    if !value.ends_with(".fab") {
        return Err(format!("{field} must end with '.fab': '{value}'"));
    }
    Ok(())
}

fn looks_like_absolute_path(value: &str) -> bool {
    value.starts_with('/') || value.starts_with('\\') || looks_like_windows_drive(value)
}

fn looks_like_windows_drive(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn resolve_contained_cases_root(suite_root: &Path) -> Result<PathBuf, String> {
    let suite_abs = fs::canonicalize(suite_root).map_err(|error| {
        format!(
            "cannot resolve suite root {}: {error}",
            suite_root.display()
        )
    })?;
    if !suite_abs.is_dir() {
        return Err(format!(
            "suite root is not a directory: {}",
            suite_abs.display()
        ));
    }
    let manifest = read_suite_manifest(&suite_abs).map_err(|error| error.message)?;
    if manifest.cases_dir.is_absolute()
        || manifest
            .cases_dir
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "cases_dir must stay relative to suite root: {}",
            manifest.cases_dir.display()
        ));
    }
    let cases_root_abs =
        fs::canonicalize(suite_abs.join(&manifest.cases_dir)).map_err(|error| {
            format!(
                "cannot resolve cases_dir {}: {error}",
                manifest.cases_dir.display()
            )
        })?;
    if !cases_root_abs.starts_with(&suite_abs) {
        return Err(format!(
            "cases_dir symlink escapes suite root: {}",
            manifest.cases_dir.display()
        ));
    }
    if !cases_root_abs.is_dir() {
        return Err(format!(
            "cases directory is not a directory: {}",
            cases_root_abs.display()
        ));
    }
    Ok(cases_root_abs)
}

fn resolve_contained_case_file(root_abs: &Path, relative_path: &str) -> Result<PathBuf, String> {
    let candidate = root_abs.join(relative_path);
    let meta = fs::symlink_metadata(&candidate)
        .map_err(|error| format!("cannot stat input {}: {error}", candidate.display()))?;
    if meta.file_type().is_symlink() {
        let resolved = fs::canonicalize(&candidate)
            .map_err(|error| format!("cannot resolve symlink {}: {error}", candidate.display()))?;
        if !resolved.starts_with(root_abs) {
            return Err(format!("symlink escapes allowed root: {relative_path}"));
        }
        if !resolved.is_file() {
            return Err(format!("input is not a regular file: {relative_path}"));
        }
        return Ok(resolved);
    }
    let resolved = fs::canonicalize(&candidate)
        .map_err(|error| format!("cannot resolve input {}: {error}", candidate.display()))?;
    if !resolved.starts_with(root_abs) {
        return Err(format!("input path escapes allowed root: {relative_path}"));
    }
    if !resolved.is_file() {
        return Err(format!("input is not a regular file: {relative_path}"));
    }
    Ok(resolved)
}

fn read_bounded_regular_file(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    let file = File::open(path)
        .map_err(|error| format!("{label}: cannot open {}: {error}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|error| format!("{label}: cannot stat {}: {error}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{label}: not a regular file: {}", path.display()));
    }
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if meta.len() > max_u64 {
        return Err(format!(
            "{label}: file size {} exceeds max_body_bytes {max_bytes}",
            meta.len()
        ));
    }
    let mut bytes = Vec::new();
    let mut reader = file.take(max_u64.saturating_add(1));
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{label}: cannot read {}: {error}", path.display()))?;
    if bytes.len() > max_bytes {
        return Err(format!(
            "{label}: file size exceeds max_body_bytes {max_bytes}"
        ));
    }
    Ok(bytes)
}

fn read_verified_blob_body(
    snapshot_abs: &Path,
    blob_ref: &BlobRef,
    limits: &ProtocolLimits,
    case_id: &str,
) -> Result<RawSectionBody, String> {
    validate_sha256("blob.sha256", &blob_ref.sha256)?;
    let expected_rel = blob_relative_path(&blob_ref.sha256);
    if blob_ref.blob != expected_rel {
        return Err(format!(
            "{case_id}: non-canonical blob path '{}' (expected '{expected_rel}')",
            blob_ref.blob
        ));
    }
    if blob_ref.bytes > limits.max_body_bytes {
        return Err(format!(
            "{case_id}: blob size {} exceeds max_body_bytes {}",
            blob_ref.bytes, limits.max_body_bytes
        ));
    }
    let blob_path = resolve_contained_case_file(snapshot_abs, &blob_ref.blob)?;
    let bytes = read_bounded_regular_file(&blob_path, limits.max_body_bytes, case_id)?;
    if bytes.len() != blob_ref.bytes {
        return Err(format!(
            "{case_id}: blob byte length mismatch (expected {}, got {})",
            blob_ref.bytes,
            bytes.len()
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|error| format!("{case_id}: blob is not valid UTF-8: {error}"))?;
    let actual_sha = handroll::sha256_hex(text.as_bytes());
    if actual_sha != blob_ref.sha256 {
        return Err(format!(
            "{case_id}: blob sha256 mismatch (expected {}, got {actual_sha})",
            blob_ref.sha256
        ));
    }
    let body = RawSectionBody {
        bytes: text.len(),
        sha256: actual_sha,
        body: text,
    };
    validate_raw_section_body("blob", &body, limits, case_id)?;
    Ok(body)
}

fn copy_and_hash_tree(
    src_root_abs: &Path,
    dest_root: &Path,
    limits: &ProtocolLimits,
) -> Result<String, String> {
    let mut hashed_files = Vec::new();
    let mut visited_dirs = BTreeSet::new();
    copy_tree_recursive(
        src_root_abs,
        src_root_abs,
        Path::new(""),
        dest_root,
        limits,
        &mut visited_dirs,
        &mut hashed_files,
    )?;
    hashed_files.sort_by(|left, right| left.0.cmp(&right.0));
    let mut buf = String::new();
    for (rel, sha) in hashed_files {
        buf.push_str(&rel);
        buf.push('\0');
        buf.push_str(&sha);
        buf.push('\n');
    }
    Ok(handroll::sha256_hex(buf.as_bytes()))
}

fn copy_tree_recursive(
    src_dir: &Path,
    src_root_abs: &Path,
    rel_prefix: &Path,
    dest_dir: &Path,
    limits: &ProtocolLimits,
    visited_dirs: &mut BTreeSet<PathBuf>,
    hashed_files: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let canonical_dir = fs::canonicalize(src_dir)
        .map_err(|error| format!("cannot resolve library dir {}: {error}", src_dir.display()))?;
    if !canonical_dir.starts_with(src_root_abs) {
        return Err(format!(
            "library directory symlink escapes library root: {}",
            src_dir.display()
        ));
    }
    if !visited_dirs.insert(canonical_dir.clone()) {
        return Ok(());
    }
    fs::create_dir_all(dest_dir).map_err(|error| {
        format!(
            "cannot create workspace context dir {}: {error}",
            dest_dir.display()
        )
    })?;
    let mut entries = fs::read_dir(&canonical_dir)
        .map_err(|error| {
            format!(
                "cannot read library dir {}: {error}",
                canonical_dir.display()
            )
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| {
            format!(
                "cannot iterate library dir {}: {error}",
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
            if !target.starts_with(src_root_abs) {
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
        let dest_path = dest_dir.join(&name);
        if target_meta.is_dir() {
            copy_tree_recursive(
                &resolved,
                src_root_abs,
                &child_rel,
                &dest_path,
                limits,
                visited_dirs,
                hashed_files,
            )?;
        } else if target_meta.is_file() {
            let bytes = read_bounded_regular_file(&resolved, limits.max_body_bytes, "library")?;
            fs::write(&dest_path, &bytes).map_err(|error| {
                format!("cannot copy library file {}: {error}", dest_path.display())
            })?;
            let rel = child_rel.to_string_lossy().replace('\\', "/");
            hashed_files.push((rel, handroll::sha256_hex(&bytes)));
        }
    }
    Ok(())
}
