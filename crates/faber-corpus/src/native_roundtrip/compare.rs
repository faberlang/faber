//! Transport-independent judgment of candidate raw outputs against the frozen A6 baseline and
//! pinned A3 canonical formatter (`native_roundtrip::compare`).
//!
//! Works directly from A6 [`BaselineResultRow`], A3 [`SectionEmitFlags`], recorded diagnostics
//! ([`RecordedDiagnostic`]), and borrowed raw candidate bytes. Exposes typed single-row
//! ([`compare_row`]) and complete-set ([`compare_case_set`]) comparisons plus explicit
//! pre-scoring baseline/formatter capability verification ([`verify_baseline_and_formatter`]).
//!
//! Has zero dependency on B1 transport records or B3 orchestration control. `#5263` converts B1
//! records into [`CandidateRecord`] values and owns the `judge --baseline DIR --responses DIR
//! --out DIR` CLI command.

#[cfg(test)]
#[path = "compare_test.rs"]
mod tests;

use crate::native_roundtrip::inventory::InventoryEntry;
use crate::native_roundtrip::normalize::{
    BlobRef, CanonicalizeFailure, CanonicalizedDocument, NormalizeStatus, SectionEmitFlags,
    canonicalize_document,
};
use crate::native_roundtrip::outcome::{
    DiagnosticKey, DiagnosticMultisetDiff, OutcomeKind, StructuredDiagnosticSummary,
    compare_diagnostic_multisets, summarize_diagnostics,
};
use crate::native_roundtrip::reference::{RecordedDiagnostic, ReferenceStage};
use crate::native_roundtrip::snapshot::{
    BaselineEligibility, BaselineResultRow, IN_PROCESS_FORMATTER_MODE, SnapshotMetadata,
    SnapshotOptions,
};
use faber_cli_core::commands::format::{BatchReconstructError, reconstruct_document_for_batch};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Schema version written into every comparison summary record.
pub const COMPARE_SCHEMA_VERSION: u32 = 1;

/// Published Phase A eligible-green baseline revision documented in
/// `docs/verification/native-roundtrip-summary.json`.
pub const PINNED_A6_GIT_REVISION: &str = "b1b97ed8c5d1377fdfcd2a953d422cb807ca735f";

/// Published Phase A eligible-green runner binary SHA-256 documented in
/// `docs/verification/native-roundtrip-summary.json`.
pub const PINNED_A6_RUNNER_BINARY_SHA256: &str =
    "117baaeacfe13e55a8b5b929371c330a2e9c1c26571179d8cb3e02cd7d0d11f0";

/// Published Phase A eligible-green formatter binary SHA-256 documented in
/// `docs/verification/native-roundtrip-summary.json`.
pub const PINNED_A6_FORMATTER_BINARY_SHA256: &str =
    "117baaeacfe13e55a8b5b929371c330a2e9c1c26571179d8cb3e02cd7d0d11f0";

/// Required canonicalizer capability name for direct consumption of reconstructed raw documents.
pub const REQUIRED_RAW_CANONICALIZER_CAPABILITY: &str =
    "native_roundtrip::normalize::canonicalize_document(reconstructed_raw_document)";

/// Default byte/line bounds applied to deterministic diff previews.
pub const DEFAULT_MAX_DIFF_BYTES: usize = 4096;
/// Default maximum line count included in bounded diff previews.
pub const DEFAULT_MAX_DIFF_LINES: usize = 40;
/// Default surrounding context lines on each side of the first differing line.
pub const DEFAULT_CONTEXT_LINES: usize = 2;

/// Bounds governing [`BoundedDiff`] generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLimits {
    /// Maximum UTF-8 bytes kept in the rendered diff preview.
    pub max_bytes: usize,
    /// Maximum lines kept in the rendered diff preview.
    pub max_lines: usize,
    /// Lines of unchanged context included before and after the first differing line.
    pub context_lines: usize,
}

impl Default for DiffLimits {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_DIFF_BYTES,
            max_lines: DEFAULT_MAX_DIFF_LINES,
            context_lines: DEFAULT_CONTEXT_LINES,
        }
    }
}

/// Top-level verdict of a complete-set comparison run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunVerdict {
    /// Baseline, formatter, set integrity, and every case comparison passed.
    Pass,
    /// One or more set-integrity or per-row checks failed.
    Fail,
    /// Scoring was blocked before any row comparison ran.
    BaselineBlocked,
}

impl RunVerdict {
    /// Return the stable lowercase string identifier for this verdict.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::BaselineBlocked => "baseline_blocked",
        }
    }
}

/// Verdict for a single judged case row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowVerdict {
    /// Case matched the baseline under all identity, provenance, canonical, and diagnostic checks.
    Match,
    /// Case failed one or more comparison checks.
    Mismatch,
}

impl RowVerdict {
    /// Return the stable lowercase string identifier for this verdict.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Match => "match",
            Self::Mismatch => "mismatch",
        }
    }
}

/// Structured classification of why a baseline/provider pair was blocked before scoring.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BaselineBlockedReason {
    /// Baseline snapshot metadata reports `complete == false`.
    SnapshotIncomplete,
    /// Baseline snapshot is not `eligible_green` or still carries eligibility blockers.
    SnapshotIneligible {
        /// Recorded snapshot eligibility status.
        eligibility: BaselineEligibility,
        /// Recorded eligibility blocker strings.
        blockers: Vec<String>,
    },
    /// Baseline snapshot has invalid or internally inconsistent provenance fields.
    InvalidBaselineData {
        /// Explanation of the invalid baseline state.
        detail: String,
    },
    /// Formatter execution mode does not match the pinned baseline mode.
    FormatterModeMismatch {
        /// Mode recorded in the baseline snapshot.
        expected: String,
        /// Mode reported by the live/configured formatter provider.
        actual: String,
    },
    /// Runner binary SHA-256 does not match the exact pinned A6 runner digest.
    RunnerIdentityMismatch {
        /// Digest recorded in the baseline snapshot.
        expected: String,
        /// Digest reported by the live/configured provider.
        actual: String,
    },
    /// Formatter binary SHA-256 does not match the exact pinned A6 formatter digest.
    FormatterIdentityMismatch {
        /// Digest recorded in the baseline snapshot.
        expected: String,
        /// Digest reported by the live/configured provider.
        actual: String,
    },
    /// Compiled Cargo feature set does not match the exact pinned baseline feature list.
    CargoFeaturesMismatch {
        /// Sorted features recorded in the baseline snapshot.
        expected: Vec<String>,
        /// Sorted features reported by the live/configured provider.
        actual: Vec<String>,
    },
    /// Harness canonical formatting options do not match the pinned baseline options.
    OptionsMismatch {
        /// Options recorded in the baseline snapshot.
        expected: SnapshotOptions,
        /// Options reported by the live/configured provider.
        actual: SnapshotOptions,
    },
    /// Pinned environment tree/file digest differs from the provider's digest.
    EnvironmentDigestMismatch {
        /// Field name (`bootstrap_pin_sha256`, `locale_content_sha256`, or
        /// `library_content_sha256`).
        field: String,
        /// Digest recorded in the baseline snapshot.
        expected: String,
        /// Digest reported by the live/configured provider.
        actual: String,
    },
    /// Pinned artifact lacks a direct raw-document canonicalization entry.
    MissingFormatterCapability {
        /// Exact missing capability required before scoring can proceed.
        missing_capability: String,
        /// Git revision of the pinned baseline artifact.
        pinned_git_revision: String,
        /// Runner binary SHA-256 of the pinned baseline artifact.
        pinned_runner_sha256: String,
        /// Human-readable explanation of why no substitute is permitted.
        detail: String,
    },
    /// Configured external formatter entry lacks proof of direct raw-document canonicalization.
    UnprovenExternalFormatter {
        /// Name or path of the external entry.
        entry: String,
        /// Specific missing proof requirement.
        reason: String,
    },
}

/// Attestation describing how a formatter provider satisfies direct raw-document canonicalization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FormatterProviderKind {
    /// Direct in-process call to A3 `normalize::canonicalize_document`.
    InProcessA3CanonicalizeDocument,
    /// Proven equivalent pinned external entry consuming reconstructed raw documents directly.
    PinnedExternalRawEntry {
        /// Entrypoint name or subcommand.
        entry: String,
        /// SHA-256 hex digest of the pinned binary backing this entry.
        binary_sha256: String,
        /// Entry accepts reconstructed raw documents directly without original source.
        accepts_reconstructed_raw_document: bool,
        /// Entry performs zero extra HIR emission before canonicalization.
        avoids_extra_hir_emission: bool,
        /// Entry never falls back to formatting original source bytes.
        avoids_original_source_shortcut: bool,
    },
    /// The pinned artifact cannot consume reconstructed raw documents directly.
    MissingEntry {
        /// Exact missing capability name.
        missing_capability: String,
        /// Explanation of what the pinned artifact provides instead.
        detail: String,
    },
}

/// Provenance asserted for a [`CanonicalFormatter`] provider and checked before scoring.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatterProvenance {
    /// SHA-256 hex digest of the runner binary.
    pub runner_binary_sha256: String,
    /// SHA-256 hex digest of the formatter binary.
    pub formatter_binary_sha256: String,
    /// Sorted Cargo features compiled into the runner/formatter binary.
    pub cargo_features: Vec<String>,
    /// Canonical formatter options.
    pub options: SnapshotOptions,
    /// SHA-256 hex digest of `bootstrap.toml`.
    pub bootstrap_pin_sha256: String,
    /// SHA-256 hex digest of `locale/`.
    pub locale_content_sha256: String,
    /// SHA-256 hex digest of the effective library home directory.
    pub library_content_sha256: String,
    /// Direct raw-document canonicalization capability declaration.
    pub provider: FormatterProviderKind,
}

impl FormatterProvenance {
    /// Build a blocked provenance descriptor stating that a pinned artifact lacks a direct
    /// raw-document canonicalization entry (for example the published `b1b97ed8c` CLI).
    #[must_use]
    pub fn missing_entry_for_metadata(metadata: &SnapshotMetadata, detail: String) -> Self {
        Self {
            runner_binary_sha256: metadata.runner_binary_sha256.clone(),
            formatter_binary_sha256: metadata.formatter_binary_sha256.clone(),
            cargo_features: metadata.cargo_features.clone(),
            options: metadata.options.clone(),
            bootstrap_pin_sha256: metadata.bootstrap_pin_sha256.clone(),
            locale_content_sha256: metadata.locale_content_sha256.clone(),
            library_content_sha256: metadata.library_content_sha256.clone(),
            provider: FormatterProviderKind::MissingEntry {
                missing_capability: REQUIRED_RAW_CANONICALIZER_CAPABILITY.to_owned(),
                detail,
            },
        }
    }
}

/// Abstract canonical formatter invoked identically on both reconstructed baseline and candidate
/// documents.
pub trait CanonicalFormatter {
    /// Provenance and capability attestation for this provider.
    fn provenance(&self) -> &FormatterProvenance;

    /// Canonicalize a complete reconstructed UTF-8 document using the pinned formatter contract.
    ///
    /// # Errors
    ///
    /// Returns [`CanonicalizeFailure`] when formatting fails, refuses recovery/header-only, or
    /// rejects invalid/protected sections.
    fn canonicalize(
        &self,
        logical_path: &Path,
        document: &str,
    ) -> Result<CanonicalizedDocument, CanonicalizeFailure>;
}

/// Direct in-process provider backed by A3 [`normalize::canonicalize_document`].
#[derive(Debug, Clone)]
pub struct InProcessA3Formatter {
    library_home: std::path::PathBuf,
    context_root: Option<std::path::PathBuf>,
    provenance: FormatterProvenance,
}

impl InProcessA3Formatter {
    /// Construct an in-process formatter provider from an explicit library home and provenance.
    #[must_use]
    pub fn new(library_home: std::path::PathBuf, provenance: FormatterProvenance) -> Self {
        Self {
            library_home,
            context_root: None,
            provenance,
        }
    }

    /// Resolve relative logical paths against `context_root` before invoking A3
    /// [`canonicalize_document`], keeping logical paths unchanged in comparison records.
    #[must_use]
    pub fn with_context_root(mut self, context_root: std::path::PathBuf) -> Self {
        self.context_root = Some(context_root);
        self
    }

    /// Construct an honest in-process formatter provider by hashing the currently executing
    /// binary, `bootstrap.toml`, `locale/`, and `library_home`.
    ///
    /// # Errors
    ///
    /// Returns an error if the current executable or any pinned directory/file cannot be read.
    pub fn from_current_process(library_home: &Path, repo_root: &Path) -> Result<Self, String> {
        let exe = std::env::current_exe()
            .map_err(|error| format!("cannot resolve current executable: {error}"))?;
        let exe_sha = sha256_file(&exe)?;
        let bootstrap_sha = sha256_file(&repo_root.join("bootstrap.toml"))?;
        let locale_sha = hash_directory_tree(&repo_root.join("locale"))?;
        let library_sha = hash_directory_tree(library_home)?;
        let provenance = FormatterProvenance {
            runner_binary_sha256: exe_sha.clone(),
            formatter_binary_sha256: exe_sha,
            cargo_features: active_cargo_features(),
            options: SnapshotOptions::canonical_default(),
            bootstrap_pin_sha256: bootstrap_sha,
            locale_content_sha256: locale_sha,
            library_content_sha256: library_sha,
            provider: FormatterProviderKind::InProcessA3CanonicalizeDocument,
        };
        Ok(Self {
            library_home: library_home.to_path_buf(),
            context_root: Some(repo_root.to_path_buf()),
            provenance,
        })
    }
}

impl CanonicalFormatter for InProcessA3Formatter {
    fn provenance(&self) -> &FormatterProvenance {
        &self.provenance
    }

    fn canonicalize(
        &self,
        logical_path: &Path,
        document: &str,
    ) -> Result<CanonicalizedDocument, CanonicalizeFailure> {
        let resolved = if logical_path.is_relative() {
            self.context_root.as_deref().map_or_else(
                || logical_path.to_path_buf(),
                |root| root.join(logical_path),
            )
        } else {
            logical_path.to_path_buf()
        };
        canonicalize_document(&resolved, document, &self.library_home)
    }
}

/// Formatter stub representing a pinned artifact that lacks a direct raw-document canonicalizer
/// entry, guaranteed to trigger [`BaselineBlockedReason::MissingFormatterCapability`] before
/// scoring.
#[derive(Debug, Clone)]
pub struct UnavailablePinnedFormatter {
    provenance: FormatterProvenance,
}

impl UnavailablePinnedFormatter {
    /// Build an unavailable provider bound to `metadata`'s provenance and describing the exact
    /// missing capability.
    #[must_use]
    pub fn for_metadata(metadata: &SnapshotMetadata, detail: String) -> Self {
        Self {
            provenance: FormatterProvenance::missing_entry_for_metadata(metadata, detail),
        }
    }
}

impl CanonicalFormatter for UnavailablePinnedFormatter {
    fn provenance(&self) -> &FormatterProvenance {
        &self.provenance
    }

    fn canonicalize(
        &self,
        logical_path: &Path,
        _document: &str,
    ) -> Result<CanonicalizedDocument, CanonicalizeFailure> {
        Err(CanonicalizeFailure {
            status: NormalizeStatus::Failed,
            stage: crate::native_roundtrip::normalize::NormalizeStage::Prepare,
            reason: Some(format!(
                "{}: pinned formatter lacks required capability {REQUIRED_RAW_CANONICALIZER_CAPABILITY}",
                logical_path.display()
            )),
            flags: SectionEmitFlags::NONE,
            source_diagnostics: Vec::new(),
            post_source_diagnostics: Vec::new(),
        })
    }
}

/// Producer-reported status for one candidate record (independent of B1 transport).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    /// Candidate completed frontend analysis and HIR-to-Faber emission cleanly.
    Emitted,
    /// Candidate rejected the input during source analysis.
    Rejected,
    /// Candidate crashed (panic, signal, abort, or abnormal process exit).
    Crashed,
    /// Candidate refused the input (capability/policy refusal).
    Refused,
    /// Candidate reported an unsupported document or construct.
    Unsupported,
    /// Candidate failed in a post-source stage (`Emit`, `CommentPreserve`, `Revalidate`).
    PostSourceFailed,
    /// Candidate hit a transport, timeout, or harness infrastructure failure.
    InfrastructureError,
}

impl CandidateStatus {
    /// Return the stable lowercase string identifier for this status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Emitted => "emitted",
            Self::Rejected => "rejected",
            Self::Crashed => "crashed",
            Self::Refused => "refused",
            Self::Unsupported => "unsupported",
            Self::PostSourceFailed => "post_source_failed",
            Self::InfrastructureError => "infrastructure_error",
        }
    }
}

/// Borrowed baseline case input drawn from A6 `results.jsonl`, optional A1 `manifest.jsonl`, and
/// original/blob bytes.
#[derive(Debug, Clone)]
pub struct BaselineCaseInput<'a> {
    /// A6 baseline result row.
    pub row: &'a BaselineResultRow,
    /// Optional A1 inventory entry (enables exact `sections` verification).
    pub inventory: Option<&'a InventoryEntry>,
    /// Original UTF-8 source document bytes (used for A3 reconstruction).
    pub original_source: &'a [u8],
    /// Baseline raw emitted `+++ faber` bytes (when `row.raw_program` is `Some`).
    pub raw_program: Option<&'a [u8]>,
    /// Baseline raw emitted `+++ faber test` bytes (when `row.raw_test` is `Some`).
    pub raw_test: Option<&'a [u8]>,
    /// Optional baseline reconstructed document bytes (cross-checked by SHA-256 when provided).
    pub reconstructed: Option<&'a [u8]>,
    /// Optional baseline canonical document bytes (cross-checked by SHA-256 when provided).
    pub canonical: Option<&'a [u8]>,
}

/// Borrowed candidate record converted from any upstream producer (such as B1 via `#5263`).
#[derive(Debug, Clone)]
pub struct CandidateRecord<'a> {
    /// Slash-separated logical path matching baseline `path`.
    pub path: &'a str,
    /// Suite-relative corpus identifier matching baseline `case_id`.
    pub case_id: &'a str,
    /// SHA-256 hex digest of original input bytes matching baseline `input_sha256`.
    pub input_sha256: &'a str,
    /// Resolved reader locale matching baseline `locale`.
    pub locale: &'a str,
    /// Optional physical section labels matching baseline inventory `sections`.
    pub sections: Option<&'a [String]>,
    /// Whether a `+++ faber` program body is present.
    pub has_program: bool,
    /// Whether a `+++ faber test` section is present.
    pub has_test_section: bool,
    /// Whether the file has a test section and no program body.
    pub test_only: bool,
    /// Optional pinned baseline `manifest_sha256` recorded by the producer (stale check).
    pub baseline_manifest_sha256: Option<&'a str>,
    /// Optional pinned baseline `results_sha256` recorded by the producer (stale check).
    pub baseline_results_sha256: Option<&'a str>,
    /// Producer-reported status.
    pub status: CandidateStatus,
    /// Exact pipeline stage reached.
    pub stage: ReferenceStage,
    /// Section execution provenance for `+++ faber` emission (`None` if no program section).
    pub program_flags: Option<SectionEmitFlags>,
    /// Section execution provenance for `+++ faber test` emission (`None` if no test section).
    pub test_flags: Option<SectionEmitFlags>,
    /// Borrowed raw emitted `+++ faber` bytes.
    pub raw_program: Option<&'a [u8]>,
    /// Borrowed raw emitted `+++ faber test` bytes.
    pub raw_test: Option<&'a [u8]>,
    /// Whether the candidate used layout/error recovery.
    pub used_recovery: bool,
    /// Whether generation output was substituted rather than genuinely emitted.
    pub generator_substituted: bool,
    /// Diagnostics emitted during `Prepare`, `SourceAnalysis`, or `Io`.
    pub source_diagnostics: &'a [RecordedDiagnostic],
    /// Diagnostics emitted during `Emit`, `CommentPreserve`, or `Revalidate`.
    pub post_source_diagnostics: &'a [RecordedDiagnostic],
    /// Diagnostics emitted during re-admission / reanalysis.
    pub reanalysis_diagnostics: &'a [RecordedDiagnostic],
    /// Optional producer detail (crash reason, refusal message, etc.).
    pub detail: Option<&'a str>,
}

/// Specific machine-readable failure kind for a row or set-integrity check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareFailureKind {
    /// Identity mismatch (`case_id`, `locale`, `sections`, or section flags).
    IdentityMismatch,
    /// Stale input hash or stale/tampered baseline artifact digest.
    StaleData,
    /// Baseline row missing from the candidate set.
    MissingCandidateRow,
    /// Candidate row not present in the baseline set.
    ExtraCandidateRow,
    /// Duplicate logical `path` or `case_id` in baseline or candidate set.
    DuplicateRow,
    /// Acceptance flipped between baseline and candidate (`emitted` vs `rejected`).
    AcceptanceFlip,
    /// Candidate reported layout or error recovery.
    RecoveryUsed,
    /// Missing/incomplete generation or re-admission flags, or substituted generator output.
    IncompleteGeneration,
    /// Missing, unexpected, or non-UTF-8 raw candidate bytes.
    InvalidRawBytes,
    /// A3 raw document reconstruction failed or was refused.
    ReconstructFailed,
    /// Pinned canonical formatter failed or refused on baseline or candidate document.
    CanonicalizeFailed,
    /// Complete canonical bytes differ between baseline and candidate documents.
    CanonicalBytesDiffer,
    /// Reject diagnostic multiset differs by phase, code, issue, stable args, or multiplicity.
    RejectMismatch,
    /// Post-source stage failure or post-source/reanalysis error diagnostic.
    PostSourceFailure,
    /// Candidate process crashed.
    CandidateCrash,
    /// Candidate refused the input (capability/policy refusal).
    CandidateRefusal,
    /// Candidate reported an unsupported result or document.
    UnsupportedResult,
    /// Candidate reported an infrastructure/transport/harness failure.
    InfrastructureError,
    /// Baseline row outcome is not an eligible `emitted` or `expected_reject` verdict.
    UnsupportedBaselineOutcome,
}

impl CompareFailureKind {
    /// Return the stable lowercase string identifier for this failure kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IdentityMismatch => "identity_mismatch",
            Self::StaleData => "stale_data",
            Self::MissingCandidateRow => "missing_candidate_row",
            Self::ExtraCandidateRow => "extra_candidate_row",
            Self::DuplicateRow => "duplicate_row",
            Self::AcceptanceFlip => "acceptance_flip",
            Self::RecoveryUsed => "recovery_used",
            Self::IncompleteGeneration => "incomplete_generation",
            Self::InvalidRawBytes => "invalid_raw_bytes",
            Self::ReconstructFailed => "reconstruct_failed",
            Self::CanonicalizeFailed => "canonicalize_failed",
            Self::CanonicalBytesDiffer => "canonical_bytes_differ",
            Self::RejectMismatch => "reject_mismatch",
            Self::PostSourceFailure => "post_source_failure",
            Self::CandidateCrash => "candidate_crash",
            Self::CandidateRefusal => "candidate_refusal",
            Self::UnsupportedResult => "unsupported_result",
            Self::InfrastructureError => "infrastructure_error",
            Self::UnsupportedBaselineOutcome => "unsupported_baseline_outcome",
        }
    }
}

/// Content-addressed digest metadata for one retained artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactDigest {
    /// Lowercase 64-character SHA-256 hex digest.
    pub sha256: String,
    /// Byte length of the artifact payload.
    pub bytes: usize,
}

impl ArtifactDigest {
    fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            sha256: handroll::sha256_hex(bytes),
            bytes: bytes.len(),
        }
    }
}

/// Digest summary of all raw, reconstructed, and canonical artifacts observed for a row.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactDigestSet {
    /// Digest of baseline raw `+++ faber` bytes.
    pub ref_raw_program: Option<ArtifactDigest>,
    /// Digest of baseline raw `+++ faber test` bytes.
    pub ref_raw_test: Option<ArtifactDigest>,
    /// Digest of A3-reconstructed baseline document.
    pub ref_reconstructed: Option<ArtifactDigest>,
    /// Digest of canonicalized baseline document.
    pub ref_canonical: Option<ArtifactDigest>,
    /// Digest of candidate raw `+++ faber` bytes.
    pub cand_raw_program: Option<ArtifactDigest>,
    /// Digest of candidate raw `+++ faber test` bytes.
    pub cand_raw_test: Option<ArtifactDigest>,
    /// Digest of A3-reconstructed candidate document.
    pub cand_reconstructed: Option<ArtifactDigest>,
    /// Digest of canonicalized candidate document.
    pub cand_canonical: Option<ArtifactDigest>,
}

/// Owned raw, reconstructed, and canonical artifact bytes kept for downstream persistence by
/// `#5263`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetainedRawArtifacts {
    /// Baseline raw `+++ faber` bytes.
    pub ref_raw_program: Option<Vec<u8>>,
    /// Baseline raw `+++ faber test` bytes.
    pub ref_raw_test: Option<Vec<u8>>,
    /// A3-reconstructed baseline document bytes.
    pub ref_reconstructed: Option<Vec<u8>>,
    /// Canonicalized baseline document bytes.
    pub ref_canonical: Option<Vec<u8>>,
    /// Candidate raw `+++ faber` bytes.
    pub cand_raw_program: Option<Vec<u8>>,
    /// Candidate raw `+++ faber test` bytes.
    pub cand_raw_test: Option<Vec<u8>>,
    /// A3-reconstructed candidate document bytes.
    pub cand_reconstructed: Option<Vec<u8>>,
    /// Canonicalized candidate document bytes.
    pub cand_canonical: Option<Vec<u8>>,
}

/// Exact location of the first byte difference between two byte slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirstDiffLocation {
    /// Zero-based byte offset of the first difference.
    pub byte_offset: usize,
    /// One-based physical line number of the difference.
    pub line: usize,
    /// One-based byte column within `line`.
    pub column: usize,
    /// Reference byte at `byte_offset`, or `None` if reference ended earlier.
    pub ref_byte: Option<u8>,
    /// Candidate byte at `byte_offset`, or `None` if candidate ended earlier.
    pub cand_byte: Option<u8>,
}

/// Bounded deterministic text preview centered on the first differing line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedDiff {
    /// First differing byte location.
    pub first_diff: FirstDiffLocation,
    /// Reference total byte length.
    pub ref_bytes: usize,
    /// Candidate total byte length.
    pub cand_bytes: usize,
    /// Bounded unified-style preview around the first difference.
    pub preview: String,
    /// `true` when the preview hit `max_bytes` or `max_lines` bounds.
    pub truncated: bool,
}

/// Preserved diagnostic context for a single judged row.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticContext {
    /// Structured A4 summaries of baseline source-phase error diagnostics.
    pub expected_source_errors: Vec<StructuredDiagnosticSummary>,
    /// Structured A4 summaries of candidate source-phase error diagnostics.
    pub candidate_source_errors: Vec<StructuredDiagnosticSummary>,
    /// Structured A4 summaries of candidate post-source error diagnostics.
    pub candidate_post_source_errors: Vec<StructuredDiagnosticSummary>,
    /// Structured A4 summaries of candidate reanalysis error diagnostics.
    pub candidate_reanalysis_errors: Vec<StructuredDiagnosticSummary>,
    /// Structured A4 summaries of formatter error diagnostics (when canonicalization failed).
    pub formatter_errors: Vec<StructuredDiagnosticSummary>,
    /// Exact A4 multiset diff on reject comparisons.
    pub reject_diff: Option<DiagnosticMultisetDiff>,
    /// Non-error candidate warnings/info separated from error diagnostics.
    pub candidate_warnings: Vec<RecordedDiagnostic>,
    /// Non-error formatter/section warnings separated from error diagnostics.
    pub section_warnings: Vec<RecordedDiagnostic>,
    /// Unknown section markers retained verbatim as anchors.
    pub unknown_sections: Vec<String>,
    /// Raw candidate source diagnostics preserved verbatim.
    pub raw_candidate_source_diagnostics: Vec<RecordedDiagnostic>,
    /// Raw candidate post-source diagnostics preserved verbatim.
    pub raw_candidate_post_source_diagnostics: Vec<RecordedDiagnostic>,
    /// Raw candidate reanalysis diagnostics preserved verbatim.
    pub raw_candidate_reanalysis_diagnostics: Vec<RecordedDiagnostic>,
}

/// Machine-readable summary for a single judged case row (excludes bulky raw artifact bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowComparisonSummary {
    /// Schema version (`1`).
    pub schema: u32,
    /// Logical slash-separated case path.
    pub path: String,
    /// Suite-relative corpus identifier.
    pub case_id: String,
    /// Original input SHA-256 hex digest.
    pub input_sha256: String,
    /// Resolved reader locale.
    pub locale: String,
    /// Baseline judged outcome.
    pub baseline_outcome: OutcomeKind,
    /// Candidate reported status.
    pub candidate_status: CandidateStatus,
    /// Candidate reported stage.
    pub candidate_stage: ReferenceStage,
    /// Row verdict (`match` or `mismatch`).
    pub verdict: RowVerdict,
    /// Machine-readable failure classification when `verdict == Mismatch`.
    pub failure_kind: Option<CompareFailureKind>,
    /// Human-readable explanation of the failure (never parsed as machine truth).
    pub reason: Option<String>,
    /// Artifact digests observed on both sides.
    pub artifacts: ArtifactDigestSet,
    /// First differing byte and bounded diff when canonical bytes differ.
    pub diff: Option<BoundedDiff>,
    /// Preserved diagnostic context, multiset diff, post-source failures, and warnings.
    pub diagnostics: DiagnosticContext,
}

/// Complete typed result of [`compare_row`], pairing the compact summary with retained raw bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowComparison {
    /// Machine-readable summary suitable for JSON/JSONL output.
    pub summary: RowComparisonSummary,
    /// Retained raw, reconstructed, and canonical bytes for downstream artifact persistence.
    pub raw_artifacts: RetainedRawArtifacts,
}

/// Set-level integrity error recorded outside a matched baseline/candidate row comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetIntegrityError {
    /// Failure classification (`MissingCandidateRow`, `ExtraCandidateRow`, `DuplicateRow`,
    /// `StaleData`, `IdentityMismatch`).
    pub kind: CompareFailureKind,
    /// Logical path associated with the error.
    pub path: String,
    /// Case ID associated with the error, when known.
    pub case_id: Option<String>,
    /// Human-readable explanation.
    pub detail: String,
}

/// Machine-readable aggregate summary emitted by [`compare_case_set`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompareSummary {
    /// Schema version (`1`).
    pub schema: u32,
    /// Top-level run verdict (`pass`, `fail`, or `baseline_blocked`).
    pub verdict: RunVerdict,
    /// Structured block reason present iff `verdict == RunVerdict::BaselineBlocked`.
    pub baseline_blocked: Option<BaselineBlockedReason>,
    /// Baseline Git revision from `snapshot.json`.
    pub baseline_git_revision: String,
    /// Baseline suite label from `snapshot.json`.
    pub baseline_suite: String,
    /// Baseline `manifest.jsonl` SHA-256 hex digest.
    pub baseline_manifest_sha256: String,
    /// Baseline `results.jsonl` SHA-256 hex digest.
    pub baseline_results_sha256: String,
    /// Baseline `canonical_corpus_sha256` digest.
    pub baseline_canonical_corpus_sha256: String,
    /// Formatter provider capability declaration used for this run.
    pub formatter_provider: FormatterProviderKind,
    /// Runner binary SHA-256 reported by the formatter provider.
    pub runner_binary_sha256: String,
    /// Formatter binary SHA-256 reported by the formatter provider.
    pub formatter_binary_sha256: String,
    /// Total rows expected from the baseline snapshot.
    pub expected_case_count: usize,
    /// Total candidate rows supplied.
    pub candidate_case_count: usize,
    /// Number of joined rows that matched.
    pub matched_count: usize,
    /// Number of joined rows that failed.
    pub failed_count: usize,
    /// Number of `emitted` baseline rows matched.
    pub emitted_matched_count: usize,
    /// Number of `expected_reject` baseline rows matched.
    pub reject_matched_count: usize,
    /// Failure counts keyed by [`CompareFailureKind::as_str`] across both row and set errors.
    pub counts_by_failure_kind: BTreeMap<String, usize>,
    /// Set-level integrity errors (omissions, extras, duplicates, stale metadata pins).
    pub set_errors: Vec<SetIntegrityError>,
    /// Sorted per-row comparison summaries.
    pub rows: Vec<RowComparisonSummary>,
}

/// Complete typed result of [`compare_case_set`], pairing [`CompareSummary`] with retained raw
/// artifact bytes keyed by logical case path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompareReport {
    /// Machine-readable aggregate summary suitable for JSON serialization.
    pub summary: CompareSummary,
    /// Retained raw, reconstructed, and canonical bytes keyed by logical path.
    pub retained_artifacts: BTreeMap<String, RetainedRawArtifacts>,
}

/// Verify snapshot eligibility, completeness, exact runner/formatter/feature/option/environment
/// identity, and direct raw-document canonicalization capability before scoring any row.
///
/// Never refreshes A6 implicitly and never allows a fresh build from `main`, original-source
/// formatting, or extra HIR emission before canonicalization to stand in.
///
/// # Errors
///
/// Returns [`BaselineBlockedReason`] describing the exact blocker before scoring begins.
pub fn verify_baseline_and_formatter(
    metadata: &SnapshotMetadata,
    provider: &FormatterProvenance,
) -> Result<(), BaselineBlockedReason> {
    if !metadata.complete {
        return Err(BaselineBlockedReason::SnapshotIncomplete);
    }
    if metadata.eligibility != BaselineEligibility::EligibleGreen
        || !metadata.eligibility_blockers.is_empty()
    {
        return Err(BaselineBlockedReason::SnapshotIneligible {
            eligibility: metadata.eligibility,
            blockers: metadata.eligibility_blockers.clone(),
        });
    }
    verify_snapshot_metadata_integrity(metadata)?;

    if provider.options.formatter_mode != metadata.options.formatter_mode {
        return Err(BaselineBlockedReason::FormatterModeMismatch {
            expected: metadata.options.formatter_mode.clone(),
            actual: provider.options.formatter_mode.clone(),
        });
    }
    if provider.runner_binary_sha256 != metadata.runner_binary_sha256 {
        return Err(BaselineBlockedReason::RunnerIdentityMismatch {
            expected: metadata.runner_binary_sha256.clone(),
            actual: provider.runner_binary_sha256.clone(),
        });
    }
    if provider.formatter_binary_sha256 != metadata.formatter_binary_sha256 {
        return Err(BaselineBlockedReason::FormatterIdentityMismatch {
            expected: metadata.formatter_binary_sha256.clone(),
            actual: provider.formatter_binary_sha256.clone(),
        });
    }
    if provider.options.formatter_mode == IN_PROCESS_FORMATTER_MODE
        && provider.formatter_binary_sha256 != provider.runner_binary_sha256
    {
        return Err(BaselineBlockedReason::FormatterIdentityMismatch {
            expected: provider.runner_binary_sha256.clone(),
            actual: provider.formatter_binary_sha256.clone(),
        });
    }

    let mut expected_features = metadata.cargo_features.clone();
    expected_features.sort();
    let mut actual_features = provider.cargo_features.clone();
    actual_features.sort();
    if actual_features != expected_features {
        return Err(BaselineBlockedReason::CargoFeaturesMismatch {
            expected: expected_features,
            actual: actual_features,
        });
    }
    if provider.options != metadata.options {
        return Err(BaselineBlockedReason::OptionsMismatch {
            expected: metadata.options.clone(),
            actual: provider.options.clone(),
        });
    }
    for (field, expected, actual) in [
        (
            "bootstrap_pin_sha256",
            &metadata.bootstrap_pin_sha256,
            &provider.bootstrap_pin_sha256,
        ),
        (
            "locale_content_sha256",
            &metadata.locale_content_sha256,
            &provider.locale_content_sha256,
        ),
        (
            "library_content_sha256",
            &metadata.library_content_sha256,
            &provider.library_content_sha256,
        ),
    ] {
        if actual != expected {
            return Err(BaselineBlockedReason::EnvironmentDigestMismatch {
                field: field.to_owned(),
                expected: expected.clone(),
                actual: actual.clone(),
            });
        }
    }

    match &provider.provider {
        FormatterProviderKind::InProcessA3CanonicalizeDocument => Ok(()),
        FormatterProviderKind::MissingEntry {
            missing_capability,
            detail,
        } => Err(BaselineBlockedReason::MissingFormatterCapability {
            missing_capability: missing_capability.clone(),
            pinned_git_revision: metadata.git_revision.clone(),
            pinned_runner_sha256: metadata.runner_binary_sha256.clone(),
            detail: detail.clone(),
        }),
        FormatterProviderKind::PinnedExternalRawEntry {
            entry,
            binary_sha256,
            accepts_reconstructed_raw_document,
            avoids_extra_hir_emission,
            avoids_original_source_shortcut,
        } => {
            if binary_sha256 != &metadata.formatter_binary_sha256 {
                return Err(BaselineBlockedReason::FormatterIdentityMismatch {
                    expected: metadata.formatter_binary_sha256.clone(),
                    actual: binary_sha256.clone(),
                });
            }
            if !*accepts_reconstructed_raw_document {
                return Err(BaselineBlockedReason::UnprovenExternalFormatter {
                    entry: entry.clone(),
                    reason: "entry is not proven to consume reconstructed raw documents directly"
                        .to_owned(),
                });
            }
            if !*avoids_extra_hir_emission {
                return Err(BaselineBlockedReason::UnprovenExternalFormatter {
                    entry: entry.clone(),
                    reason: "entry performs extra HIR emission before canonicalization".to_owned(),
                });
            }
            if !*avoids_original_source_shortcut {
                return Err(BaselineBlockedReason::UnprovenExternalFormatter {
                    entry: entry.clone(),
                    reason: "entry may fall back to formatting original source bytes".to_owned(),
                });
            }
            Ok(())
        }
    }
}

/// Compare one candidate record against one baseline case input using the supplied pinned
/// formatter.
///
/// Validates identity, stale hashes, full generation and re-admission flags, recovery absence,
/// raw byte UTF-8 validity, A3 reconstruction, pinned canonicalization on both baseline and
/// candidate documents, exact byte equality, or A4 reject diagnostic multiset equality.
#[must_use]
pub fn compare_row(
    baseline: &BaselineCaseInput<'_>,
    candidate: &CandidateRecord<'_>,
    formatter: &dyn CanonicalFormatter,
    diff_limits: DiffLimits,
) -> RowComparison {
    let mut ctx = build_initial_context(baseline.row, candidate);
    let mut raw_artifacts = capture_initial_raw_artifacts(baseline, candidate);

    if let Some((kind, reason)) = check_row_identity_and_stale(baseline, candidate) {
        return finish_mismatch(
            baseline.row,
            candidate,
            kind,
            reason,
            None,
            ctx,
            raw_artifacts,
        );
    }

    if candidate.used_recovery {
        return finish_mismatch(
            baseline.row,
            candidate,
            CompareFailureKind::RecoveryUsed,
            "candidate used layout or error recovery".to_owned(),
            None,
            ctx,
            raw_artifacts,
        );
    }

    if candidate.generator_substituted {
        return finish_mismatch(
            baseline.row,
            candidate,
            CompareFailureKind::IncompleteGeneration,
            "candidate substituted generator output instead of emitting genuinely".to_owned(),
            None,
            ctx,
            raw_artifacts,
        );
    }

    if let Some((kind, reason)) = check_candidate_terminal_status(candidate) {
        return finish_mismatch(
            baseline.row,
            candidate,
            kind,
            reason,
            None,
            ctx,
            raw_artifacts,
        );
    }

    match baseline.row.judged.outcome {
        OutcomeKind::Emitted => compare_emitted_row(
            baseline,
            candidate,
            formatter,
            diff_limits,
            &mut ctx,
            &mut raw_artifacts,
        ),
        OutcomeKind::ExpectedReject => {
            compare_reject_row(baseline, candidate, &mut ctx, raw_artifacts)
        }
        other => finish_mismatch(
            baseline.row,
            candidate,
            CompareFailureKind::UnsupportedBaselineOutcome,
            format!(
                "baseline row outcome '{}' is not eligible for candidate comparison",
                other.as_str()
            ),
            None,
            ctx,
            raw_artifacts,
        ),
    }
}

/// Verify baseline eligibility and formatter capability first, enforce complete-set integrity
/// (omissions, extras, duplicates, stale metadata pins), join by `(path, input_sha256)`, and
/// judge every row deterministically.
#[must_use]
pub fn compare_case_set(
    metadata: &SnapshotMetadata,
    baselines: &[BaselineCaseInput<'_>],
    candidates: &[CandidateRecord<'_>],
    formatter: &dyn CanonicalFormatter,
    diff_limits: DiffLimits,
) -> CompareReport {
    let provider = formatter.provenance();
    if let Err(reason) = verify_baseline_and_formatter(metadata, provider) {
        return blocked_report(
            metadata,
            provider,
            baselines.len(),
            candidates.len(),
            reason,
        );
    }

    let mut set_errors = Vec::new();
    let mut baseline_by_path: BTreeMap<&str, &BaselineCaseInput<'_>> = BTreeMap::new();
    let mut baseline_case_ids: BTreeSet<&str> = BTreeSet::new();
    for base in baselines {
        if baseline_by_path
            .insert(base.row.path.as_str(), base)
            .is_some()
        {
            set_errors.push(SetIntegrityError {
                kind: CompareFailureKind::DuplicateRow,
                path: base.row.path.clone(),
                case_id: Some(base.row.case_id.clone()),
                detail: format!("duplicate baseline path: {}", base.row.path),
            });
        }
        if !baseline_case_ids.insert(base.row.case_id.as_str()) {
            set_errors.push(SetIntegrityError {
                kind: CompareFailureKind::DuplicateRow,
                path: base.row.path.clone(),
                case_id: Some(base.row.case_id.clone()),
                detail: format!("duplicate baseline case_id: {}", base.row.case_id),
            });
        }
    }

    if baseline_by_path.len() != metadata.reconciliation.inventoried_count {
        set_errors.push(SetIntegrityError {
            kind: CompareFailureKind::StaleData,
            path: metadata.suite.clone(),
            case_id: None,
            detail: format!(
                "baseline row count {} does not match snapshot inventoried_count {}",
                baseline_by_path.len(),
                metadata.reconciliation.inventoried_count
            ),
        });
    }

    let mut candidate_by_path: BTreeMap<&str, &CandidateRecord<'_>> = BTreeMap::new();
    let mut candidate_case_ids: BTreeSet<&str> = BTreeSet::new();
    for cand in candidates {
        if candidate_by_path.insert(cand.path, cand).is_some() {
            set_errors.push(SetIntegrityError {
                kind: CompareFailureKind::DuplicateRow,
                path: cand.path.to_owned(),
                case_id: Some(cand.case_id.to_owned()),
                detail: format!("duplicate candidate path: {}", cand.path),
            });
        }
        if !candidate_case_ids.insert(cand.case_id) {
            set_errors.push(SetIntegrityError {
                kind: CompareFailureKind::DuplicateRow,
                path: cand.path.to_owned(),
                case_id: Some(cand.case_id.to_owned()),
                detail: format!("duplicate candidate case_id: {}", cand.case_id),
            });
        }
    }

    let mut rows = Vec::with_capacity(baseline_by_path.len());
    let mut retained_artifacts = BTreeMap::new();
    let mut matched_count = 0usize;
    let mut failed_count = 0usize;
    let mut emitted_matched_count = 0usize;
    let mut reject_matched_count = 0usize;

    for (path, base) in &baseline_by_path {
        let Some(cand) = candidate_by_path.get(path).copied() else {
            set_errors.push(SetIntegrityError {
                kind: CompareFailureKind::MissingCandidateRow,
                path: (*path).to_owned(),
                case_id: Some(base.row.case_id.clone()),
                detail: format!("candidate set omitted baseline case {path}"),
            });
            continue;
        };

        let stale_pin_error = check_candidate_snapshot_pins(metadata, cand);
        let comparison = if let Some(detail) = stale_pin_error {
            let ctx = build_initial_context(base.row, cand);
            let raw = capture_initial_raw_artifacts(base, cand);
            finish_mismatch(
                base.row,
                cand,
                CompareFailureKind::StaleData,
                detail,
                None,
                ctx,
                raw,
            )
        } else {
            compare_row(base, cand, formatter, diff_limits)
        };

        match comparison.summary.verdict {
            RowVerdict::Match => {
                matched_count += 1;
                match comparison.summary.baseline_outcome {
                    OutcomeKind::Emitted => emitted_matched_count += 1,
                    OutcomeKind::ExpectedReject => reject_matched_count += 1,
                    _ => {}
                }
            }
            RowVerdict::Mismatch => {
                failed_count += 1;
            }
        }
        retained_artifacts.insert((*path).to_owned(), comparison.raw_artifacts);
        rows.push(comparison.summary);
    }

    for (path, cand) in &candidate_by_path {
        if !baseline_by_path.contains_key(path) {
            set_errors.push(SetIntegrityError {
                kind: CompareFailureKind::ExtraCandidateRow,
                path: (*path).to_owned(),
                case_id: Some(cand.case_id.to_owned()),
                detail: format!("candidate set contains extra case {path} absent from baseline"),
            });
        }
    }

    set_errors.sort_by(|left, right| {
        left.kind
            .cmp(&right.kind)
            .then_with(|| left.path.cmp(&right.path))
            .then_with(|| left.detail.cmp(&right.detail))
    });
    rows.sort_by(|left, right| left.path.cmp(&right.path));

    let mut counts_by_failure_kind = BTreeMap::new();
    for err in &set_errors {
        *counts_by_failure_kind
            .entry(err.kind.as_str().to_owned())
            .or_insert(0) += 1;
    }
    for row in &rows {
        if let Some(kind) = row.failure_kind {
            *counts_by_failure_kind
                .entry(kind.as_str().to_owned())
                .or_insert(0) += 1;
        }
    }

    let verdict = if set_errors.is_empty() && failed_count == 0 {
        RunVerdict::Pass
    } else {
        RunVerdict::Fail
    };

    CompareReport {
        summary: CompareSummary {
            schema: COMPARE_SCHEMA_VERSION,
            verdict,
            baseline_blocked: None,
            baseline_git_revision: metadata.git_revision.clone(),
            baseline_suite: metadata.suite.clone(),
            baseline_manifest_sha256: metadata.manifest_sha256.clone(),
            baseline_results_sha256: metadata.results_sha256.clone(),
            baseline_canonical_corpus_sha256: metadata.canonical_corpus_sha256.clone(),
            formatter_provider: provider.provider.clone(),
            runner_binary_sha256: provider.runner_binary_sha256.clone(),
            formatter_binary_sha256: provider.formatter_binary_sha256.clone(),
            expected_case_count: baseline_by_path.len(),
            candidate_case_count: candidates.len(),
            matched_count,
            failed_count,
            emitted_matched_count,
            reject_matched_count,
            counts_by_failure_kind,
            set_errors,
            rows,
        },
        retained_artifacts,
    }
}

/// Compute the first differing byte offset (with 1-based line and byte column) and a bounded
/// deterministic preview centered on the differing line.
///
/// Returns `None` iff `reference == candidate`.
#[must_use]
pub fn compute_first_diff(
    reference: &[u8],
    candidate: &[u8],
    limits: DiffLimits,
) -> Option<BoundedDiff> {
    let common_len = reference.len().min(candidate.len());
    let first_offset = reference
        .iter()
        .zip(candidate.iter())
        .position(|(left, right)| left != right)
        .or_else(|| (reference.len() != candidate.len()).then_some(common_len))?;

    let (line, column) = line_and_column(reference, first_offset);
    let first_diff = FirstDiffLocation {
        byte_offset: first_offset,
        line,
        column,
        ref_byte: reference.get(first_offset).copied(),
        cand_byte: candidate.get(first_offset).copied(),
    };

    let (preview, truncated) = build_bounded_preview(reference, candidate, line, limits);
    Some(BoundedDiff {
        first_diff,
        ref_bytes: reference.len(),
        cand_bytes: candidate.len(),
        preview,
        truncated,
    })
}

fn verify_snapshot_metadata_integrity(
    metadata: &SnapshotMetadata,
) -> Result<(), BaselineBlockedReason> {
    if metadata.git_dirty {
        return Err(BaselineBlockedReason::InvalidBaselineData {
            detail: "baseline git_dirty=true cannot be used as an eligible baseline".to_owned(),
        });
    }
    if metadata.case_filter.is_some() || metadata.reconciliation.case_filter.is_some() {
        return Err(BaselineBlockedReason::InvalidBaselineData {
            detail: "partial --case filter baseline cannot be used for full comparison".to_owned(),
        });
    }
    if !metadata.reconciliation.discrepancies.is_empty() {
        return Err(BaselineBlockedReason::InvalidBaselineData {
            detail: format!(
                "baseline reconciliation carries {} discrepancy(ies)",
                metadata.reconciliation.discrepancies.len()
            ),
        });
    }
    if metadata.reconciliation.inventoried_count != metadata.reconciliation.discovered_case_count
        || metadata.reconciliation.inventoried_count != metadata.reconciliation.filesystem_fab_count
    {
        return Err(BaselineBlockedReason::InvalidBaselineData {
            detail: format!(
                "baseline inventory incomplete: inventoried={} discovered={} filesystem={}",
                metadata.reconciliation.inventoried_count,
                metadata.reconciliation.discovered_case_count,
                metadata.reconciliation.filesystem_fab_count
            ),
        });
    }
    for (outcome, count) in &metadata.counts_by_outcome {
        if *count > 0 && outcome != "emitted" && outcome != "expected_reject" {
            return Err(BaselineBlockedReason::InvalidBaselineData {
                detail: format!("baseline contains {count} ineligible '{outcome}' case(s)"),
            });
        }
    }
    Ok(())
}

fn blocked_report(
    metadata: &SnapshotMetadata,
    provider: &FormatterProvenance,
    expected_case_count: usize,
    candidate_case_count: usize,
    reason: BaselineBlockedReason,
) -> CompareReport {
    CompareReport {
        summary: CompareSummary {
            schema: COMPARE_SCHEMA_VERSION,
            verdict: RunVerdict::BaselineBlocked,
            baseline_blocked: Some(reason),
            baseline_git_revision: metadata.git_revision.clone(),
            baseline_suite: metadata.suite.clone(),
            baseline_manifest_sha256: metadata.manifest_sha256.clone(),
            baseline_results_sha256: metadata.results_sha256.clone(),
            baseline_canonical_corpus_sha256: metadata.canonical_corpus_sha256.clone(),
            formatter_provider: provider.provider.clone(),
            runner_binary_sha256: provider.runner_binary_sha256.clone(),
            formatter_binary_sha256: provider.formatter_binary_sha256.clone(),
            expected_case_count,
            candidate_case_count,
            matched_count: 0,
            failed_count: 0,
            emitted_matched_count: 0,
            reject_matched_count: 0,
            counts_by_failure_kind: BTreeMap::new(),
            set_errors: Vec::new(),
            rows: Vec::new(),
        },
        retained_artifacts: BTreeMap::new(),
    }
}

fn check_candidate_snapshot_pins(
    metadata: &SnapshotMetadata,
    cand: &CandidateRecord<'_>,
) -> Option<String> {
    if let Some(pinned_manifest) = cand.baseline_manifest_sha256
        && pinned_manifest != metadata.manifest_sha256
    {
        return Some(format!(
            "stale candidate baseline_manifest_sha256: candidate={pinned_manifest} baseline={}",
            metadata.manifest_sha256
        ));
    }
    if let Some(pinned_results) = cand.baseline_results_sha256
        && pinned_results != metadata.results_sha256
    {
        return Some(format!(
            "stale candidate baseline_results_sha256: candidate={pinned_results} baseline={}",
            metadata.results_sha256
        ));
    }
    None
}

fn check_row_identity_and_stale(
    baseline: &BaselineCaseInput<'_>,
    candidate: &CandidateRecord<'_>,
) -> Option<(CompareFailureKind, String)> {
    let row = baseline.row;
    if let Some(inv) = baseline.inventory {
        if inv.path != row.path
            || inv.case_id != row.case_id
            || inv.input_sha256 != row.input_sha256
            || inv.locale != row.locale
            || inv.has_program != row.has_program
            || inv.has_test_section != row.has_test_section
            || inv.test_only != row.test_only
        {
            return Some((
                CompareFailureKind::IdentityMismatch,
                format!(
                    "baseline inventory/result identity mismatch for {}",
                    row.path
                ),
            ));
        }
    }

    let orig_sha = handroll::sha256_hex(baseline.original_source);
    if orig_sha != row.input_sha256 {
        return Some((
            CompareFailureKind::StaleData,
            format!(
                "original source sha256 mismatch for {}: actual={orig_sha} baseline={}",
                row.path, row.input_sha256
            ),
        ));
    }

    if candidate.path != row.path {
        return Some((
            CompareFailureKind::IdentityMismatch,
            format!(
                "logical path mismatch: candidate='{}' baseline='{}'",
                candidate.path, row.path
            ),
        ));
    }
    if candidate.input_sha256 != row.input_sha256 {
        return Some((
            CompareFailureKind::StaleData,
            format!(
                "stale input_sha256 for {}: candidate={} baseline={}",
                row.path, candidate.input_sha256, row.input_sha256
            ),
        ));
    }
    if candidate.case_id != row.case_id {
        return Some((
            CompareFailureKind::IdentityMismatch,
            format!(
                "case_id mismatch for {}: candidate='{}' baseline='{}'",
                row.path, candidate.case_id, row.case_id
            ),
        ));
    }
    if candidate.locale != row.locale {
        return Some((
            CompareFailureKind::IdentityMismatch,
            format!(
                "locale mismatch for {}: candidate='{}' baseline='{}'",
                row.path, candidate.locale, row.locale
            ),
        ));
    }
    if candidate.has_program != row.has_program
        || candidate.has_test_section != row.has_test_section
        || candidate.test_only != row.test_only
    {
        return Some((
            CompareFailureKind::IdentityMismatch,
            format!(
                "section flags mismatch for {}: candidate=(prog={}, test={}, test_only={}) baseline=(prog={}, test={}, test_only={})",
                row.path,
                candidate.has_program,
                candidate.has_test_section,
                candidate.test_only,
                row.has_program,
                row.has_test_section,
                row.test_only
            ),
        ));
    }
    if let (Some(inv), Some(cand_sections)) = (baseline.inventory, candidate.sections)
        && cand_sections != inv.sections.as_slice()
    {
        return Some((
            CompareFailureKind::IdentityMismatch,
            format!(
                "sections list mismatch for {}: candidate={cand_sections:?} baseline={:?}",
                row.path, inv.sections
            ),
        ));
    }

    None
}

fn check_candidate_terminal_status(
    candidate: &CandidateRecord<'_>,
) -> Option<(CompareFailureKind, String)> {
    let detail_suffix = candidate
        .detail
        .map_or_else(String::new, |detail| format!(": {detail}"));
    match candidate.status {
        CandidateStatus::Emitted | CandidateStatus::Rejected => None,
        CandidateStatus::Crashed => Some((
            CompareFailureKind::CandidateCrash,
            format!(
                "candidate crashed at stage {}{detail_suffix}",
                candidate.stage.as_str()
            ),
        )),
        CandidateStatus::Refused => Some((
            CompareFailureKind::CandidateRefusal,
            format!(
                "candidate refused input at stage {}{detail_suffix}",
                candidate.stage.as_str()
            ),
        )),
        CandidateStatus::Unsupported => Some((
            CompareFailureKind::UnsupportedResult,
            format!(
                "candidate reported unsupported result at stage {}{detail_suffix}",
                candidate.stage.as_str()
            ),
        )),
        CandidateStatus::PostSourceFailed => Some((
            CompareFailureKind::PostSourceFailure,
            format!(
                "candidate failed post-source at stage {}{detail_suffix}",
                candidate.stage.as_str()
            ),
        )),
        CandidateStatus::InfrastructureError => Some((
            CompareFailureKind::InfrastructureError,
            format!(
                "candidate infrastructure error at stage {}{detail_suffix}",
                candidate.stage.as_str()
            ),
        )),
    }
}

fn compare_emitted_row(
    baseline: &BaselineCaseInput<'_>,
    candidate: &CandidateRecord<'_>,
    formatter: &dyn CanonicalFormatter,
    diff_limits: DiffLimits,
    ctx: &mut DiagnosticContext,
    raw_artifacts: &mut RetainedRawArtifacts,
) -> RowComparison {
    let row = baseline.row;

    if candidate.status == CandidateStatus::Rejected {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::AcceptanceFlip,
            "baseline accepted and emitted case, but candidate rejected it".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    if !ctx.candidate_source_errors.is_empty() {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::IncompleteGeneration,
            "emitted candidate carried source error diagnostics".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    if !ctx.candidate_post_source_errors.is_empty() || !ctx.candidate_reanalysis_errors.is_empty() {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::PostSourceFailure,
            "emitted candidate carried post-source or reanalysis error diagnostics".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    if let Some((kind, reason)) = check_section_flags_and_readmission(row, candidate) {
        return finish_mismatch(
            row,
            candidate,
            kind,
            reason,
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    if let Some((kind, reason)) = verify_baseline_blob_bytes(row, baseline) {
        return finish_mismatch(
            row,
            candidate,
            kind,
            reason,
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    let original_str = match std::str::from_utf8(baseline.original_source) {
        Ok(text) => text,
        Err(error) => {
            return finish_mismatch(
                row,
                candidate,
                CompareFailureKind::InvalidRawBytes,
                format!("original source is not valid UTF-8: {error}"),
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    };

    let (ref_prog_str, ref_test_str) = match decode_required_sections(
        row.has_program,
        row.has_test_section,
        baseline.raw_program,
        baseline.raw_test,
        "baseline",
    ) {
        Ok(pair) => pair,
        Err(reason) => {
            return finish_mismatch(
                row,
                candidate,
                CompareFailureKind::InvalidRawBytes,
                reason,
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    };

    let (cand_prog_str, cand_test_str) = match decode_required_sections(
        row.has_program,
        row.has_test_section,
        candidate.raw_program,
        candidate.raw_test,
        "candidate",
    ) {
        Ok(pair) => pair,
        Err(reason) => {
            return finish_mismatch(
                row,
                candidate,
                CompareFailureKind::InvalidRawBytes,
                reason,
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    };

    let logical_path = Path::new(&row.path);
    let ref_reconstructed = match reconstruct_document_for_batch(
        logical_path,
        original_str,
        ref_prog_str,
        ref_test_str,
    ) {
        Ok(assembled) => {
            extend_unique_diagnostics(
                &mut ctx.section_warnings,
                assembled.warnings.iter().map(record_formatter_diagnostic),
            );
            ctx.unknown_sections.extend(assembled.unknown_sections);
            assembled.document
        }
        Err(error) => {
            return finish_mismatch(
                row,
                candidate,
                CompareFailureKind::ReconstructFailed,
                format!(
                    "baseline reconstruction failed: {}",
                    format_reconstruct_error(&error)
                ),
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    };
    raw_artifacts.ref_reconstructed = Some(ref_reconstructed.as_bytes().to_vec());

    if let Some(expected_blob) = row.reconstructed.as_ref() {
        let actual_sha = handroll::sha256_hex(ref_reconstructed.as_bytes());
        if actual_sha != expected_blob.sha256 {
            return finish_mismatch(
                row,
                candidate,
                CompareFailureKind::StaleData,
                format!(
                    "reconstructed baseline document sha256 mismatch: actual={actual_sha} recorded={}",
                    expected_blob.sha256
                ),
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    }

    let cand_reconstructed = match reconstruct_document_for_batch(
        logical_path,
        original_str,
        cand_prog_str,
        cand_test_str,
    ) {
        Ok(assembled) => {
            extend_unique_diagnostics(
                &mut ctx.section_warnings,
                assembled.warnings.iter().map(record_formatter_diagnostic),
            );
            ctx.unknown_sections.extend(assembled.unknown_sections);
            assembled.document
        }
        Err(error) => {
            return finish_mismatch(
                row,
                candidate,
                CompareFailureKind::ReconstructFailed,
                format!(
                    "candidate reconstruction failed: {}",
                    format_reconstruct_error(&error)
                ),
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    };
    raw_artifacts.cand_reconstructed = Some(cand_reconstructed.as_bytes().to_vec());

    let ref_canon = match formatter.canonicalize(logical_path, &ref_reconstructed) {
        Ok(doc) => doc,
        Err(failure) => {
            record_canonicalize_failure(ctx, &failure);
            let kind = failure_kind_from_normalize(failure.status);
            return finish_mismatch(
                row,
                candidate,
                kind,
                format!(
                    "baseline canonicalization failed: {}",
                    format_canonicalize_failure(&failure)
                ),
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    };
    raw_artifacts.ref_canonical = Some(ref_canon.document.as_bytes().to_vec());
    if let Some((kind, reason)) = verify_canonicalized_output(row, &ref_canon, "baseline", ctx) {
        return finish_mismatch(
            row,
            candidate,
            kind,
            reason,
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }
    if let Some(expected_blob) = row.canonical.as_ref()
        && ref_canon.sha256 != expected_blob.sha256
    {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::StaleData,
            format!(
                "baseline canonical document sha256 mismatch: actual={} recorded={}",
                ref_canon.sha256, expected_blob.sha256
            ),
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    let cand_canon = match formatter.canonicalize(logical_path, &cand_reconstructed) {
        Ok(doc) => doc,
        Err(failure) => {
            record_canonicalize_failure(ctx, &failure);
            let kind = failure_kind_from_normalize(failure.status);
            return finish_mismatch(
                row,
                candidate,
                kind,
                format!(
                    "candidate canonicalization failed: {}",
                    format_canonicalize_failure(&failure)
                ),
                None,
                ctx.clone(),
                raw_artifacts.clone(),
            );
        }
    };
    raw_artifacts.cand_canonical = Some(cand_canon.document.as_bytes().to_vec());
    if let Some((kind, reason)) = verify_canonicalized_output(row, &cand_canon, "candidate", ctx) {
        return finish_mismatch(
            row,
            candidate,
            kind,
            reason,
            None,
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    extend_unique_diagnostics(&mut ctx.section_warnings, ref_canon.warnings);
    extend_unique_diagnostics(&mut ctx.section_warnings, cand_canon.warnings);
    ctx.unknown_sections.extend(ref_canon.unknown_sections);
    ctx.unknown_sections.extend(cand_canon.unknown_sections);
    ctx.unknown_sections.sort();
    ctx.unknown_sections.dedup();

    if let Some(diff) = compute_first_diff(
        ref_canon.document.as_bytes(),
        cand_canon.document.as_bytes(),
        diff_limits,
    ) {
        let reason = format!(
            "canonical bytes differ at byte {} (line {}, col {})",
            diff.first_diff.byte_offset, diff.first_diff.line, diff.first_diff.column
        );
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::CanonicalBytesDiffer,
            reason,
            Some(diff),
            ctx.clone(),
            raw_artifacts.clone(),
        );
    }

    RowComparison {
        summary: RowComparisonSummary {
            schema: COMPARE_SCHEMA_VERSION,
            path: row.path.clone(),
            case_id: row.case_id.clone(),
            input_sha256: row.input_sha256.clone(),
            locale: row.locale.clone(),
            baseline_outcome: row.judged.outcome,
            candidate_status: candidate.status,
            candidate_stage: candidate.stage,
            verdict: RowVerdict::Match,
            failure_kind: None,
            reason: None,
            artifacts: digest_set(raw_artifacts),
            diff: None,
            diagnostics: ctx.clone(),
        },
        raw_artifacts: raw_artifacts.clone(),
    }
}

fn compare_reject_row(
    baseline: &BaselineCaseInput<'_>,
    candidate: &CandidateRecord<'_>,
    ctx: &mut DiagnosticContext,
    raw_artifacts: RetainedRawArtifacts,
) -> RowComparison {
    let row = baseline.row;

    if candidate.status == CandidateStatus::Emitted {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::AcceptanceFlip,
            "baseline rejected case, but candidate accepted and emitted it".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    if !ctx.candidate_post_source_errors.is_empty() || !ctx.candidate_reanalysis_errors.is_empty() {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::PostSourceFailure,
            "rejected candidate carried post-source or reanalysis error diagnostics".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    if !matches!(
        candidate.stage,
        ReferenceStage::Prepare | ReferenceStage::SourceAnalysis
    ) {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::PostSourceFailure,
            format!(
                "candidate rejected at non-source stage {}",
                candidate.stage.as_str()
            ),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    if candidate.raw_program.is_some() || candidate.raw_test.is_some() {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::InvalidRawBytes,
            "rejected candidate must not attach raw emitted section bytes".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    if !row.judged.post_source_errors.is_empty() {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::StaleData,
            "baseline expected_reject row unexpectedly carries post-source errors".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    let expected_keys: Vec<DiagnosticKey> = row
        .judged
        .source_diagnostics
        .iter()
        .filter(|diag| is_error_severity(diag))
        .map(DiagnosticKey::from_recorded)
        .collect();
    if expected_keys.is_empty() {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::StaleData,
            "baseline expected_reject row carries no source error diagnostics".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }
    let summary_keys = expand_summary_keys(&row.judged.source_errors);
    let consistency = compare_diagnostic_multisets(&summary_keys, &expected_keys);
    if !consistency.matches {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::StaleData,
            "baseline source_errors summary does not match source_diagnostics".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    let observed_keys: Vec<DiagnosticKey> = candidate
        .source_diagnostics
        .iter()
        .filter(|diag| is_error_severity(diag))
        .map(DiagnosticKey::from_recorded)
        .collect();
    if observed_keys.is_empty() {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::RejectMismatch,
            "rejected candidate carried no source error diagnostics".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    let diff = compare_diagnostic_multisets(&expected_keys, &observed_keys);
    let matches = diff.matches;
    ctx.reject_diff = Some(diff);
    if !matches {
        return finish_mismatch(
            row,
            candidate,
            CompareFailureKind::RejectMismatch,
            "candidate reject diagnostics do not match baseline by phase, code, issue, stable args, and multiplicity".to_owned(),
            None,
            ctx.clone(),
            raw_artifacts,
        );
    }

    RowComparison {
        summary: RowComparisonSummary {
            schema: COMPARE_SCHEMA_VERSION,
            path: row.path.clone(),
            case_id: row.case_id.clone(),
            input_sha256: row.input_sha256.clone(),
            locale: row.locale.clone(),
            baseline_outcome: row.judged.outcome,
            candidate_status: candidate.status,
            candidate_stage: candidate.stage,
            verdict: RowVerdict::Match,
            failure_kind: None,
            reason: None,
            artifacts: digest_set(&raw_artifacts),
            diff: None,
            diagnostics: ctx.clone(),
        },
        raw_artifacts,
    }
}

fn check_section_flags_and_readmission(
    row: &BaselineResultRow,
    candidate: &CandidateRecord<'_>,
) -> Option<(CompareFailureKind, String)> {
    if row.has_program {
        let base_flags = row.program_flags;
        if !base_flags.is_some_and(SectionEmitFlags::all_passed) {
            return Some((
                CompareFailureKind::IncompleteGeneration,
                "baseline program section did not pass full generation and re-admission".to_owned(),
            ));
        }
        if !candidate
            .program_flags
            .is_some_and(SectionEmitFlags::all_passed)
        {
            return Some((
                CompareFailureKind::IncompleteGeneration,
                "candidate program section did not pass full generation and re-admission"
                    .to_owned(),
            ));
        }
    } else if candidate.program_flags.is_some() || candidate.raw_program.is_some() {
        return Some((
            CompareFailureKind::IdentityMismatch,
            "non-program candidate unexpectedly carried program flags or raw bytes".to_owned(),
        ));
    }

    if row.has_test_section {
        let base_flags = row.test_flags;
        if !base_flags.is_some_and(SectionEmitFlags::all_passed) {
            return Some((
                CompareFailureKind::IncompleteGeneration,
                "baseline test section did not pass full generation and re-admission".to_owned(),
            ));
        }
        if !candidate
            .test_flags
            .is_some_and(SectionEmitFlags::all_passed)
        {
            return Some((
                CompareFailureKind::IncompleteGeneration,
                "candidate test section did not pass full generation and re-admission".to_owned(),
            ));
        }
    } else if candidate.test_flags.is_some() || candidate.raw_test.is_some() {
        return Some((
            CompareFailureKind::IdentityMismatch,
            "non-test candidate unexpectedly carried test flags or raw bytes".to_owned(),
        ));
    }

    if candidate.stage != ReferenceStage::Complete {
        return Some((
            CompareFailureKind::IncompleteGeneration,
            format!(
                "emitted candidate must reach stage complete, got {}",
                candidate.stage.as_str()
            ),
        ));
    }

    None
}

fn verify_baseline_blob_bytes(
    row: &BaselineResultRow,
    baseline: &BaselineCaseInput<'_>,
) -> Option<(CompareFailureKind, String)> {
    for (label, expected_ref, supplied) in [
        (
            "raw_program",
            row.raw_program.as_ref(),
            baseline.raw_program,
        ),
        ("raw_test", row.raw_test.as_ref(), baseline.raw_test),
    ] {
        if let Some(blob_ref) = expected_ref {
            let Some(bytes) = supplied else {
                return Some((
                    CompareFailureKind::InvalidRawBytes,
                    format!("missing baseline {label} bytes"),
                ));
            };
            if let Some(reason) = verify_blob_bytes(label, blob_ref, bytes) {
                return Some((CompareFailureKind::StaleData, reason));
            }
        }
    }
    for (label, expected_ref, supplied) in [
        (
            "reconstructed",
            row.reconstructed.as_ref(),
            baseline.reconstructed,
        ),
        ("canonical", row.canonical.as_ref(), baseline.canonical),
    ] {
        if let (Some(blob_ref), Some(bytes)) = (expected_ref, supplied)
            && let Some(reason) = verify_blob_bytes(label, blob_ref, bytes)
        {
            return Some((CompareFailureKind::StaleData, reason));
        }
    }
    None
}

fn verify_blob_bytes(label: &str, blob_ref: &BlobRef, bytes: &[u8]) -> Option<String> {
    if bytes.len() != blob_ref.bytes {
        return Some(format!(
            "baseline {label} length mismatch: actual={} recorded={}",
            bytes.len(),
            blob_ref.bytes
        ));
    }
    let sha = handroll::sha256_hex(bytes);
    if sha != blob_ref.sha256 {
        return Some(format!(
            "baseline {label} sha256 mismatch: actual={sha} recorded={}",
            blob_ref.sha256
        ));
    }
    None
}

fn decode_required_sections<'a>(
    has_program: bool,
    has_test_section: bool,
    raw_program: Option<&'a [u8]>,
    raw_test: Option<&'a [u8]>,
    side: &str,
) -> Result<(Option<&'a str>, Option<&'a str>), String> {
    let prog = if has_program {
        let bytes = raw_program
            .ok_or_else(|| format!("{side} is missing required raw `+++ faber` bytes"))?;
        let text = std::str::from_utf8(bytes).map_err(|error| {
            format!("{side} raw `+++ faber` bytes are not valid UTF-8: {error}")
        })?;
        Some(text)
    } else if raw_program.is_some() {
        return Err(format!(
            "{side} unexpectedly provided raw `+++ faber` bytes"
        ));
    } else {
        None
    };

    let test = if has_test_section {
        let bytes = raw_test
            .ok_or_else(|| format!("{side} is missing required raw `+++ faber test` bytes"))?;
        let text = std::str::from_utf8(bytes).map_err(|error| {
            format!("{side} raw `+++ faber test` bytes are not valid UTF-8: {error}")
        })?;
        Some(text)
    } else if raw_test.is_some() {
        return Err(format!(
            "{side} unexpectedly provided raw `+++ faber test` bytes"
        ));
    } else {
        None
    };

    Ok((prog, test))
}

fn verify_canonicalized_output(
    row: &BaselineResultRow,
    doc: &CanonicalizedDocument,
    side: &str,
    ctx: &mut DiagnosticContext,
) -> Option<(CompareFailureKind, String)> {
    let errors: Vec<RecordedDiagnostic> = doc
        .source_diagnostics
        .iter()
        .chain(doc.post_source_diagnostics.iter())
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();
    if !errors.is_empty() {
        ctx.formatter_errors = summarize_diagnostics(&errors);
        return Some((
            CompareFailureKind::CanonicalizeFailed,
            format!("{side} canonicalization returned error diagnostics"),
        ));
    }
    if row.has_program && !doc.program_reemitted {
        return Some((
            CompareFailureKind::IncompleteGeneration,
            format!("{side} canonicalizer did not re-emit `+++ faber` section"),
        ));
    }
    if row.has_test_section && !doc.test_reemitted {
        return Some((
            CompareFailureKind::IncompleteGeneration,
            format!("{side} canonicalizer did not re-emit `+++ faber test` section"),
        ));
    }
    None
}

fn record_canonicalize_failure(ctx: &mut DiagnosticContext, failure: &CanonicalizeFailure) {
    let errors: Vec<RecordedDiagnostic> = failure
        .source_diagnostics
        .iter()
        .chain(failure.post_source_diagnostics.iter())
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();
    if !errors.is_empty() {
        ctx.formatter_errors = summarize_diagnostics(&errors);
    }
}

const fn failure_kind_from_normalize(status: NormalizeStatus) -> CompareFailureKind {
    match status {
        NormalizeStatus::RecoveryRefused => CompareFailureKind::RecoveryUsed,
        NormalizeStatus::HeaderOnlyRefused | NormalizeStatus::ProtectedContent => {
            CompareFailureKind::UnsupportedResult
        }
        NormalizeStatus::InvalidSections
        | NormalizeStatus::Failed
        | NormalizeStatus::Normalized => CompareFailureKind::CanonicalizeFailed,
    }
}

fn format_reconstruct_error(error: &BatchReconstructError) -> String {
    match error {
        BatchReconstructError::InvalidSections { reason }
        | BatchReconstructError::MissingSection { reason, .. }
        | BatchReconstructError::MissingEmittedBody { reason, .. }
        | BatchReconstructError::ProtectedContent { reason, .. } => reason.clone(),
    }
}

fn format_canonicalize_failure(failure: &CanonicalizeFailure) -> String {
    failure.reason.clone().unwrap_or_else(|| {
        format!(
            "status={} stage={}",
            failure.status.as_str(),
            failure.stage.as_str()
        )
    })
}

fn record_formatter_diagnostic(
    diagnostic: &radix::module::diagnostics::Diagnostic,
) -> RecordedDiagnostic {
    let severity = match diagnostic.severity {
        radix::module::diagnostics::Severity::Error => "error",
        radix::module::diagnostics::Severity::Warning => "warning",
        radix::module::diagnostics::Severity::Info => "info",
    }
    .to_owned();
    let args = diagnostic
        .args
        .iter()
        .map(
            |arg| crate::native_roundtrip::reference::RecordedDiagnosticArg {
                name: arg.name.to_owned(),
                value: arg.value.clone(),
            },
        )
        .collect();
    let span = diagnostic
        .span
        .map(|span| crate::native_roundtrip::reference::RecordedSpan {
            start: span.start,
            end: span.end,
        });
    RecordedDiagnostic {
        severity,
        phase: diagnostic.phase.to_string(),
        code: diagnostic.code.map(str::to_owned),
        diagnostic_id: diagnostic.diagnostic_id.map(|id| id.to_string()),
        issue: diagnostic.issue().map(str::to_owned),
        args,
        span,
        line: diagnostic.line,
    }
}

fn build_initial_context(
    row: &BaselineResultRow,
    candidate: &CandidateRecord<'_>,
) -> DiagnosticContext {
    let cand_source_errors: Vec<RecordedDiagnostic> = candidate
        .source_diagnostics
        .iter()
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();
    let cand_post_errors: Vec<RecordedDiagnostic> = candidate
        .post_source_diagnostics
        .iter()
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();
    let cand_reanalysis_errors: Vec<RecordedDiagnostic> = candidate
        .reanalysis_diagnostics
        .iter()
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();
    let candidate_warnings: Vec<RecordedDiagnostic> = candidate
        .source_diagnostics
        .iter()
        .chain(candidate.post_source_diagnostics.iter())
        .chain(candidate.reanalysis_diagnostics.iter())
        .filter(|diag| is_warning_or_info(diag))
        .cloned()
        .collect();

    DiagnosticContext {
        expected_source_errors: row.judged.source_errors.clone(),
        candidate_source_errors: summarize_diagnostics(&cand_source_errors),
        candidate_post_source_errors: summarize_diagnostics(&cand_post_errors),
        candidate_reanalysis_errors: summarize_diagnostics(&cand_reanalysis_errors),
        formatter_errors: Vec::new(),
        reject_diff: None,
        candidate_warnings,
        section_warnings: row.section_warnings.clone(),
        unknown_sections: row.unknown_sections.clone(),
        raw_candidate_source_diagnostics: candidate.source_diagnostics.to_vec(),
        raw_candidate_post_source_diagnostics: candidate.post_source_diagnostics.to_vec(),
        raw_candidate_reanalysis_diagnostics: candidate.reanalysis_diagnostics.to_vec(),
    }
}

fn capture_initial_raw_artifacts(
    baseline: &BaselineCaseInput<'_>,
    candidate: &CandidateRecord<'_>,
) -> RetainedRawArtifacts {
    RetainedRawArtifacts {
        ref_raw_program: baseline.raw_program.map(<[u8]>::to_vec),
        ref_raw_test: baseline.raw_test.map(<[u8]>::to_vec),
        ref_reconstructed: baseline.reconstructed.map(<[u8]>::to_vec),
        ref_canonical: baseline.canonical.map(<[u8]>::to_vec),
        cand_raw_program: candidate.raw_program.map(<[u8]>::to_vec),
        cand_raw_test: candidate.raw_test.map(<[u8]>::to_vec),
        cand_reconstructed: None,
        cand_canonical: None,
    }
}

fn digest_set(raw: &RetainedRawArtifacts) -> ArtifactDigestSet {
    ArtifactDigestSet {
        ref_raw_program: raw
            .ref_raw_program
            .as_deref()
            .map(ArtifactDigest::from_bytes),
        ref_raw_test: raw.ref_raw_test.as_deref().map(ArtifactDigest::from_bytes),
        ref_reconstructed: raw
            .ref_reconstructed
            .as_deref()
            .map(ArtifactDigest::from_bytes),
        ref_canonical: raw.ref_canonical.as_deref().map(ArtifactDigest::from_bytes),
        cand_raw_program: raw
            .cand_raw_program
            .as_deref()
            .map(ArtifactDigest::from_bytes),
        cand_raw_test: raw.cand_raw_test.as_deref().map(ArtifactDigest::from_bytes),
        cand_reconstructed: raw
            .cand_reconstructed
            .as_deref()
            .map(ArtifactDigest::from_bytes),
        cand_canonical: raw
            .cand_canonical
            .as_deref()
            .map(ArtifactDigest::from_bytes),
    }
}

fn finish_mismatch(
    row: &BaselineResultRow,
    candidate: &CandidateRecord<'_>,
    kind: CompareFailureKind,
    reason: String,
    diff: Option<BoundedDiff>,
    diagnostics: DiagnosticContext,
    raw_artifacts: RetainedRawArtifacts,
) -> RowComparison {
    RowComparison {
        summary: RowComparisonSummary {
            schema: COMPARE_SCHEMA_VERSION,
            path: row.path.clone(),
            case_id: row.case_id.clone(),
            input_sha256: row.input_sha256.clone(),
            locale: row.locale.clone(),
            baseline_outcome: row.judged.outcome,
            candidate_status: candidate.status,
            candidate_stage: candidate.stage,
            verdict: RowVerdict::Mismatch,
            failure_kind: Some(kind),
            reason: Some(reason),
            artifacts: digest_set(&raw_artifacts),
            diff,
            diagnostics,
        },
        raw_artifacts,
    }
}

fn expand_summary_keys(summaries: &[StructuredDiagnosticSummary]) -> Vec<DiagnosticKey> {
    let mut keys = Vec::new();
    for summary in summaries {
        for _ in 0..summary.multiplicity {
            keys.push(summary.key.clone());
        }
    }
    keys
}

fn is_error_severity(diag: &RecordedDiagnostic) -> bool {
    diag.severity == "error"
}

fn is_warning_or_info(diag: &RecordedDiagnostic) -> bool {
    diag.severity == "warning" || diag.severity == "info"
}

fn line_and_column(bytes: &[u8], offset: usize) -> (usize, usize) {
    let end = offset.min(bytes.len());
    let mut line = 1usize;
    let mut column = 1usize;
    for &byte in bytes.get(..end).unwrap_or(&[]) {
        if byte == b'\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

fn extend_unique_diagnostics(
    target: &mut Vec<RecordedDiagnostic>,
    incoming: impl IntoIterator<Item = RecordedDiagnostic>,
) {
    for diag in incoming {
        if !target.contains(&diag) {
            target.push(diag);
        }
    }
}

fn format_visible_line_ending(line: &str) -> String {
    line.replace('\r', "\\r").replace('\n', "\\n")
}

fn build_bounded_preview(
    reference: &[u8],
    candidate: &[u8],
    diff_line_1based: usize,
    limits: DiffLimits,
) -> (String, bool) {
    let ref_text = String::from_utf8_lossy(reference);
    let cand_text = String::from_utf8_lossy(candidate);
    let ref_lines: Vec<&str> = ref_text.split_inclusive('\n').collect();
    let cand_lines: Vec<&str> = cand_text.split_inclusive('\n').collect();
    let total_lines = ref_lines.len().max(cand_lines.len());
    let center = diff_line_1based.saturating_sub(1);
    let start = center.saturating_sub(limits.context_lines);
    let end = center
        .saturating_add(limits.context_lines)
        .saturating_add(1)
        .min(total_lines);

    let mut preview = String::new();
    let mut emitted_lines = 0usize;
    let mut truncated = start > 0 || end < total_lines;

    for idx in start..end {
        let ref_line = ref_lines.get(idx).copied();
        let cand_line = cand_lines.get(idx).copied();
        let line_no = idx + 1;
        let entries: Vec<String> = match (ref_line, cand_line) {
            (Some(left), Some(right)) if left == right => {
                vec![format!(
                    " {line_no}| {}\n",
                    left.trim_end_matches(['\r', '\n'])
                )]
            }
            (Some(left), Some(right)) => {
                let left_body = left.trim_end_matches(['\r', '\n']);
                let right_body = right.trim_end_matches(['\r', '\n']);
                if left_body == right_body {
                    vec![
                        format!("-{line_no}| {}\n", format_visible_line_ending(left)),
                        format!("+{line_no}| {}\n", format_visible_line_ending(right)),
                    ]
                } else {
                    vec![
                        format!("-{line_no}| {left_body}\n"),
                        format!("+{line_no}| {right_body}\n"),
                    ]
                }
            }
            (Some(left), None) => {
                let body = left.trim_end_matches(['\r', '\n']);
                if body.is_empty() {
                    vec![format!(
                        "-{line_no}| {}\n",
                        format_visible_line_ending(left)
                    )]
                } else {
                    vec![format!("-{line_no}| {body}\n")]
                }
            }
            (None, Some(right)) => {
                let body = right.trim_end_matches(['\r', '\n']);
                if body.is_empty() {
                    vec![format!(
                        "+{line_no}| {}\n",
                        format_visible_line_ending(right)
                    )]
                } else {
                    vec![format!("+{line_no}| {body}\n")]
                }
            }
            (None, None) => Vec::new(),
        };
        for entry in entries {
            if emitted_lines >= limits.max_lines {
                truncated = true;
                return (preview, truncated);
            }
            if preview.len().saturating_add(entry.len()) > limits.max_bytes {
                let remaining = limits.max_bytes.saturating_sub(preview.len());
                if remaining > 0 {
                    preview.push_str(truncate_utf8_prefix(&entry, remaining));
                }
                truncated = true;
                return (preview, truncated);
            }
            preview.push_str(&entry);
            emitted_lines += 1;
        }
    }

    (preview, truncated)
}

fn truncate_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or("")
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    Ok(handroll::sha256_hex(&bytes))
}

pub(crate) fn hash_directory_tree(root: &Path) -> Result<String, String> {
    let canonical = fs::canonicalize(root)
        .map_err(|error| format!("cannot resolve directory {}: {error}", root.display()))?;
    if !canonical.is_dir() {
        return Err(format!("path is not a directory: {}", canonical.display()));
    }
    let mut visited_dirs = BTreeSet::new();
    let mut files = Vec::new();
    collect_tree_files(
        &canonical,
        &canonical,
        Path::new(""),
        &mut visited_dirs,
        &mut files,
    )?;
    files.sort_by(|left, right| left.0.cmp(&right.0));
    let mut buf = String::new();
    for (rel, sha) in files {
        buf.push_str(&rel);
        buf.push('\0');
        buf.push_str(&sha);
        buf.push('\n');
    }
    Ok(handroll::sha256_hex(buf.as_bytes()))
}

fn collect_tree_files(
    dir: &Path,
    root: &Path,
    rel_prefix: &Path,
    visited_dirs: &mut BTreeSet<PathBuf>,
    out: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let canonical_dir = fs::canonicalize(dir)
        .map_err(|error| format!("cannot resolve directory {}: {error}", dir.display()))?;
    if !canonical_dir.starts_with(root) {
        return Err(format!("directory symlink escapes root: {}", dir.display()));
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
                return Err(format!("symlink escapes root: {}", path.display()));
            }
            target
        } else {
            path
        };
        let target_meta = fs::metadata(&resolved)
            .map_err(|error| format!("cannot stat {}: {error}", resolved.display()))?;
        let child_rel = rel_prefix.join(&name);
        if target_meta.is_dir() {
            collect_tree_files(&resolved, root, &child_rel, visited_dirs, out)?;
        } else if target_meta.is_file() {
            let rel = child_rel.to_string_lossy().replace('\\', "/");
            let sha = sha256_file(&resolved)?;
            out.push((rel, sha));
        }
    }
    Ok(())
}

fn active_cargo_features() -> Vec<String> {
    let mut features = Vec::new();
    for (enabled, name) in [
        (cfg!(feature = "corpus-rust"), "corpus-rust"),
        (cfg!(feature = "device"), "device"),
        (cfg!(feature = "device-runtime"), "device-runtime"),
        (cfg!(feature = "full-targets"), "full-targets"),
        (cfg!(feature = "hir-faber"), "hir-faber"),
        (cfg!(feature = "hir-fhir"), "hir-fhir"),
        (cfg!(feature = "kir"), "kir"),
        (cfg!(feature = "kir-amdgcn"), "kir-amdgcn"),
        (cfg!(feature = "kir-amdgcn-direct"), "kir-amdgcn-direct"),
        (cfg!(feature = "lir"), "lir"),
        (cfg!(feature = "mir-clif"), "mir-clif"),
        (cfg!(feature = "mir-fmir"), "mir-fmir"),
        (cfg!(feature = "mir-metal"), "mir-metal"),
        (
            cfg!(feature = "prebuilt-clif-runtime"),
            "prebuilt-clif-runtime",
        ),
        (cfg!(feature = "private-tests"), "private-tests"),
        (cfg!(feature = "run"), "run"),
        (cfg!(feature = "test-device"), "test-device"),
    ] {
        if enabled {
            features.push(name.to_owned());
        }
    }
    features.sort();
    features
}
