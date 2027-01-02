//! Document reconstruction and frozen canonical formatter entry points for native roundtrip.
//!
//! Builds on A1's deterministic [`inventory::run_inventory`] and `radix_format`'s staged
//! program/test re-emitters to:
//! 1. Capture genuine raw `+++ faber` and/or `+++ faber test` bodies (including test-only files)
//!    and reconstruct the complete raw document `R` via
//!    `faber_cli_core::commands::format::reconstruct_document_for_batch`.
//! 2. Expose [`canonicalize_document`] (`canonical(doc)`), pinned to `FormatStyle::Canonical`,
//!    `width = None`, and same source locale (no locale translation), failing closed on
//!    `HeaderOnly` fallbacks, layout-only recovery, invalid sections, protected content, or any
//!    program/test re-emission failure.
//! 3. Persist deterministic `normalize.jsonl`, `normalize_summary.json`, and content-addressed
//!    blobs under `blobs/sha256/<prefix>/<sha256>.fab`.

#[cfg(test)]
#[path = "normalize_test.rs"]
mod tests;

use crate::native_roundtrip::inventory::{InventoryEntry, run_inventory};
use crate::native_roundtrip::reference::{RecordedDiagnostic, RecordedDiagnosticArg, RecordedSpan};
use faber_cli_core::commands::format::{
    BatchFormatOutcome, BatchReconstructError, canonicalize_document_for_batch,
    prepare_format_session, reconstruct_document_for_batch,
};
use faber_cli_core::library::reconfigure_library_home_for_input_with_override;
use radix::module::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase, Severity};
use radix::module::driver::faber_format::{
    FaberReemitStage, reemit_faber_staged, reemit_faber_test_section_staged,
};
use radix::module::driver::split_frontmatter;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Schema version written into every `normalize.jsonl` row and `normalize_summary.json`.
pub const NORMALIZE_SCHEMA_VERSION: u32 = 1;

/// Canonical formatter contract pinned by [`canonicalize_document`].
pub const CANONICAL_STYLE_LABEL: &str = "canonical";

/// Outcome classification for one corpus file during normalize (reconstruct + canonicalize).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizeStatus {
    /// Every present Faber section genuinely re-emitted, reconstructed into `R`, and
    /// canonicalized into `canonical(R)` with zero error diagnostics.
    Normalized,
    /// Document requires a header-only fallback (for example IR-only), which is refused.
    HeaderOnlyRefused,
    /// Malformed section layout that CLI formatting would try to recover was refused.
    RecoveryRefused,
    /// Frontmatter/section syntax is invalid or a target section is missing.
    InvalidSections,
    /// Rewriting would mutate a signed/protected document (`E1978`).
    ProtectedContent,
    /// Preparation, analysis, emission, comment preservation, revalidation, or I/O failed.
    Failed,
}

impl NormalizeStatus {
    /// Return the stable lowercase string identifier for this status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normalized => "normalized",
            Self::HeaderOnlyRefused => "header_only_refused",
            Self::RecoveryRefused => "recovery_refused",
            Self::InvalidSections => "invalid_sections",
            Self::ProtectedContent => "protected_content",
            Self::Failed => "failed",
        }
    }
}

/// Exact pipeline stage reached for one corpus file during normalize.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizeStage {
    /// Raw emission, reconstruction, and canonicalization all completed cleanly.
    Complete,
    /// Session preparation, frontmatter peeling, or locale/library setup failed.
    Prepare,
    /// Source analysis failed on the program or test section.
    SourceAnalysis,
    /// HIR-to-Faber emission (or self-import stripping) failed.
    Emit,
    /// Inline comment preservation failed.
    CommentPreserve,
    /// Revalidation (reanalysis, meaning, or structure) failed.
    Revalidate,
    /// Reconstruction of `R` from emitted program/test bodies failed or was refused.
    Reconstruct,
    /// Canonicalization of `R` failed or was refused.
    Canonicalize,
    /// Filesystem I/O or UTF-8 decoding failed.
    Io,
}

impl NormalizeStage {
    /// Return the stable lowercase string identifier for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Prepare => "prepare",
            Self::SourceAnalysis => "source_analysis",
            Self::Emit => "emit",
            Self::CommentPreserve => "comment_preserve",
            Self::Revalidate => "revalidate",
            Self::Reconstruct => "reconstruct",
            Self::Canonicalize => "canonicalize",
            Self::Io => "io",
        }
    }
}

impl From<FaberReemitStage> for NormalizeStage {
    fn from(stage: FaberReemitStage) -> Self {
        match stage {
            FaberReemitStage::Prepare => Self::Prepare,
            FaberReemitStage::SourceAnalysis => Self::SourceAnalysis,
            FaberReemitStage::Emit => Self::Emit,
            FaberReemitStage::CommentPreserve => Self::CommentPreserve,
            FaberReemitStage::Revalidate => Self::Revalidate,
            FaberReemitStage::Complete => Self::Complete,
        }
    }
}

/// Captured metadata for one content-addressed UTF-8 blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobRef {
    /// Lowercase 64-character SHA-256 hex digest.
    pub sha256: String,
    /// UTF-8 byte length.
    pub bytes: usize,
    /// Relative path under `--out` (`"blobs/sha256/<ab>/<sha256>.fab"`).
    pub blob: String,
}

/// Execution provenance flags for one staged Faber re-emission pass (`faber` or `faber test`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionEmitFlags {
    /// Whether semantic analysis of the input section executed.
    pub analysis_ran: bool,
    /// Whether the HIR-to-Faber generator step executed.
    pub generator_invoked: bool,
    /// Whether emitted-source reanalysis executed.
    pub reanalysis_ran: bool,
    /// Whether emitted-source reanalysis and all preservation gates passed.
    pub reanalysis_passed: bool,
}

impl SectionEmitFlags {
    /// All flags false (not yet executed).
    pub const NONE: Self = Self {
        analysis_ran: false,
        generator_invoked: false,
        reanalysis_ran: false,
        reanalysis_passed: false,
    };

    /// Whether every genuine-generation gate passed.
    #[must_use]
    pub const fn all_passed(self) -> bool {
        self.analysis_ran && self.generator_invoked && self.reanalysis_ran && self.reanalysis_passed
    }
}

/// Result of calling the frozen [`canonicalize_document`] entry point on a complete document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalizedDocument {
    /// Complete canonical UTF-8 document produced by `FormatStyle::Canonical`, `width = None`,
    /// same source locale.
    pub document: String,
    /// Content-addressed SHA-256 hex digest of `document`.
    pub sha256: String,
    /// Non-fatal formatter warnings (for example stale S-expression IR sections dropped).
    pub warnings: Vec<RecordedDiagnostic>,
    /// Unknown section markers retained verbatim as anchors.
    pub unknown_sections: Vec<String>,
    /// Whether a `+++ faber` program body was genuinely re-emitted.
    pub program_reemitted: bool,
    /// Whether a `+++ faber test` section was genuinely re-emitted.
    pub test_reemitted: bool,
    /// Non-error diagnostics produced during `Prepare` / `SourceAnalysis`.
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Non-error diagnostics produced during `Emit` / `CommentPreserve` / `Revalidate`.
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
}

/// Fail-closed refusal or failure returned by [`canonicalize_document`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalizeFailure {
    /// Exact refusal/failure classification.
    pub status: NormalizeStatus,
    /// Exact stage that failed or refused.
    pub stage: NormalizeStage,
    /// Human-readable refusal reason (when refused without compiler diagnostics).
    pub reason: Option<String>,
    /// Execution flags from the failing section (when applicable).
    pub flags: SectionEmitFlags,
    /// Diagnostics produced during `Prepare` / `SourceAnalysis`.
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Diagnostics produced during `Emit` / `CommentPreserve` / `Revalidate`.
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
}

/// Result of genuinely emitting reference section bodies and reconstructing `R`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconstructedReference {
    /// Raw emitted program body (when `has_program`).
    pub raw_program: Option<String>,
    /// Raw emitted `+++ faber test` body (when `has_test_section`).
    pub raw_test: Option<String>,
    /// Complete reconstructed UTF-8 document `R`.
    pub reconstructed: String,
    /// Execution flags for the program section (when `has_program`).
    pub program_flags: Option<SectionEmitFlags>,
    /// Execution flags for the `+++ faber test` section (when `has_test_section`).
    pub test_flags: Option<SectionEmitFlags>,
    /// Non-fatal section warnings produced during reconstruction.
    pub warnings: Vec<RecordedDiagnostic>,
    /// Unknown section markers retained verbatim as anchors.
    pub unknown_sections: Vec<String>,
    /// Non-error diagnostics produced during `Prepare` / `SourceAnalysis`.
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Non-error diagnostics produced during `Emit` / `CommentPreserve` / `Revalidate`.
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
}

/// Failure from [`emit_reference_sections_and_reconstruct`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconstructReferenceFailure {
    /// Exact failure classification.
    pub status: NormalizeStatus,
    /// Exact stage that failed.
    pub stage: NormalizeStage,
    /// Human-readable reason (when failed outside compiler diagnostics).
    pub reason: Option<String>,
    /// Execution flags for the program section (when attempted).
    pub program_flags: Option<SectionEmitFlags>,
    /// Execution flags for the `+++ faber test` section (when attempted).
    pub test_flags: Option<SectionEmitFlags>,
    /// Diagnostics produced during `Prepare` / `SourceAnalysis`.
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Diagnostics produced during `Emit` / `CommentPreserve` / `Revalidate`.
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
}

/// One deterministic row written to `normalize.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizeEntry {
    /// Schema version (`1`).
    pub schema: u32,
    /// Slash-separated relative path (primary sort key, matching `inventory.jsonl`).
    pub path: String,
    /// Suite-relative corpus identifier.
    pub case_id: String,
    /// SHA-256 hex digest of the raw input file bytes.
    pub input_sha256: String,
    /// Resolved reader locale (`en`, `la`, etc.).
    pub locale: String,
    /// Pinned canonical formatter style label (`"canonical"`).
    pub canonical_style: String,
    /// Whether a Faber program body is structurally present.
    pub has_program: bool,
    /// Whether a `+++ faber test` section is present.
    pub has_test_section: bool,
    /// Whether the file has a test section and no program body.
    pub test_only: bool,
    /// Normalize outcome classification.
    pub status: NormalizeStatus,
    /// Exact stage reached or failed.
    pub stage: NormalizeStage,
    /// Human-readable refusal/failure reason when applicable.
    pub reason: Option<String>,
    /// Execution provenance for raw program emission (`None` if no program section).
    pub program_flags: Option<SectionEmitFlags>,
    /// Execution provenance for raw `+++ faber test` emission (`None` if no test section).
    pub test_flags: Option<SectionEmitFlags>,
    /// Content-addressed blob reference for the raw emitted program body.
    pub raw_program: Option<BlobRef>,
    /// Content-addressed blob reference for the raw emitted `+++ faber test` body.
    pub raw_test: Option<BlobRef>,
    /// Content-addressed blob reference for the reconstructed document `R`.
    pub reconstructed: Option<BlobRef>,
    /// Content-addressed blob reference for `canonical(R)`.
    pub canonical: Option<BlobRef>,
    /// Whether canonicalization genuinely re-emitted the program section.
    pub canonical_program_reemitted: bool,
    /// Whether canonicalization genuinely re-emitted the `+++ faber test` section.
    pub canonical_test_reemitted: bool,
    /// Non-fatal section warnings collected during reconstruction or canonicalization.
    pub section_warnings: Vec<RecordedDiagnostic>,
    /// Unknown section markers retained verbatim as anchors.
    pub unknown_sections: Vec<String>,
    /// Diagnostics emitted during `Prepare`, `SourceAnalysis`, or `Io`.
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Diagnostics emitted during `Emit`, `CommentPreserve`, or `Revalidate`.
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
}

/// Deterministic aggregate summary written to `normalize_summary.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizeSummary {
    /// Schema version (`1`).
    pub schema: u32,
    /// Suite path label.
    pub suite: String,
    /// Optional `--case` filter label.
    pub case_filter: Option<String>,
    /// Effective library-home directory label.
    pub library_home: String,
    /// Pinned canonical formatter style label (`"canonical"`).
    pub canonical_style: String,
    /// Total rows recorded in `normalize.jsonl`.
    pub total_count: usize,
    /// Row counts grouped by status string.
    pub counts_by_status: BTreeMap<String, usize>,
    /// Row counts grouped by stage string.
    pub counts_by_stage: BTreeMap<String, usize>,
    /// Row counts grouped by reader locale.
    pub counts_by_locale: BTreeMap<String, usize>,
    /// Count of normalized test-only rows.
    pub test_only_normalized_count: usize,
    /// Count of normalized mixed (`has_program && has_test_section`) rows.
    pub mixed_test_normalized_count: usize,
}

/// Complete in-memory output of a normalize run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizeOutput {
    /// Sorted per-case rows.
    pub entries: Vec<NormalizeEntry>,
    /// Deterministic aggregate summary.
    pub summary: NormalizeSummary,
    /// Content-addressed blobs keyed by relative path (`blobs/sha256/<ab>/<sha256>.fab`).
    pub blobs: BTreeMap<String, Vec<u8>>,
}

/// Frozen canonicalizer entry point (`canonical(doc)`): format any complete UTF-8 document with
/// pinned `FormatStyle::Canonical`, `width = None`, and the document's own source locale.
///
/// **Full-section canonical formatter contract:**
/// - Program-only documents match `faber format --canonical --stdout`
///   (`format_single_doc_with_style(..., FormatStyle::Canonical, ...)`) byte-for-byte on identical
///   input.
/// - Test-bearing documents (mixed and test-only) canonicalize BOTH `+++ faber` (when present) and
///   `+++ faber test` via `reemit_faber_test_section_staged(..., FormatStyle::Canonical)`, whereas
///   the existing `faber format` CLI leaves `+++ faber test` verbatim (CLI defaults remain
///   unchanged).
///
/// Fails closed on `HeaderOnly` fallbacks, layout-only recovery, invalid sections, protected
/// content (`E1978`), or any program/test re-emission failure. Never silently reuses a program or
/// test body on error.
///
/// # Errors
///
/// Returns [`CanonicalizeFailure`] with exact status, stage, reason, and structured diagnostics.
pub fn canonicalize_document(
    path: &Path,
    document: &str,
    library_home: &Path,
) -> Result<CanonicalizedDocument, CanonicalizeFailure> {
    reconfigure_library_home_for_input_with_override(Some(library_home), path, true);
    match canonicalize_document_for_batch(path, document) {
        BatchFormatOutcome::Full {
            document,
            warnings,
            unknown_sections,
            program_reemitted,
            test_reemitted,
            source_diagnostics,
            post_source_diagnostics,
        } => {
            let sha256 = handroll::sha256_hex(document.as_bytes());
            Ok(CanonicalizedDocument {
                document,
                sha256,
                warnings: warnings.iter().map(record_diagnostic).collect(),
                unknown_sections,
                program_reemitted,
                test_reemitted,
                source_diagnostics: source_diagnostics.iter().map(record_diagnostic).collect(),
                post_source_diagnostics: post_source_diagnostics
                    .iter()
                    .map(record_diagnostic)
                    .collect(),
            })
        }
        BatchFormatOutcome::HeaderOnlyRefused {
            reason,
            diagnostics,
        } => Err(CanonicalizeFailure {
            status: NormalizeStatus::HeaderOnlyRefused,
            stage: NormalizeStage::Canonicalize,
            reason: Some(reason),
            flags: SectionEmitFlags::NONE,
            source_diagnostics: diagnostics.iter().map(record_diagnostic).collect(),
            post_source_diagnostics: Vec::new(),
        }),
        BatchFormatOutcome::RecoveryRefused { reason } => Err(CanonicalizeFailure {
            status: NormalizeStatus::RecoveryRefused,
            stage: NormalizeStage::Canonicalize,
            reason: Some(reason),
            flags: SectionEmitFlags::NONE,
            source_diagnostics: Vec::new(),
            post_source_diagnostics: Vec::new(),
        }),
        BatchFormatOutcome::InvalidSections { reason } => Err(CanonicalizeFailure {
            status: NormalizeStatus::InvalidSections,
            stage: NormalizeStage::Canonicalize,
            reason: Some(reason),
            flags: SectionEmitFlags::NONE,
            source_diagnostics: Vec::new(),
            post_source_diagnostics: Vec::new(),
        }),
        BatchFormatOutcome::ProtectedContent {
            reason,
            diagnostics,
        } => Err(CanonicalizeFailure {
            status: NormalizeStatus::ProtectedContent,
            stage: NormalizeStage::Canonicalize,
            reason: Some(reason),
            flags: SectionEmitFlags::NONE,
            source_diagnostics: diagnostics.iter().map(record_diagnostic).collect(),
            post_source_diagnostics: Vec::new(),
        }),
        BatchFormatOutcome::Failed {
            stage,
            analysis_ran,
            generator_invoked,
            reanalysis_ran,
            reanalysis_passed,
            source_diagnostics,
            post_source_diagnostics,
        } => Err(CanonicalizeFailure {
            status: NormalizeStatus::Failed,
            stage: NormalizeStage::from(stage),
            reason: None,
            flags: SectionEmitFlags {
                analysis_ran,
                generator_invoked,
                reanalysis_ran,
                reanalysis_passed,
            },
            source_diagnostics: source_diagnostics.iter().map(record_diagnostic).collect(),
            post_source_diagnostics: post_source_diagnostics
                .iter()
                .map(record_diagnostic)
                .collect(),
        }),
    }
}

/// Genuinely re-emit all present Faber sections (`+++ faber` and/or `+++ faber test`, including
/// test-only files) at the source locale (`FormatStyle::Preserve`, `width = None`) and reconstruct
/// the complete raw document `R` over `source`'s non-Faber structure.
///
/// # Errors
///
/// Returns [`ReconstructReferenceFailure`] without any fabricated payload whenever section
/// preparation, analysis, emission, comment preservation, revalidation, or reconstruction fails.
pub fn emit_reference_sections_and_reconstruct(
    path: &Path,
    source: &str,
    library_home: &Path,
) -> Result<ReconstructedReference, ReconstructReferenceFailure> {
    let name = path.display().to_string();
    let split = split_frontmatter(source).map_err(|error| ReconstructReferenceFailure {
        status: NormalizeStatus::InvalidSections,
        stage: NormalizeStage::Reconstruct,
        reason: Some(format!("{name}: {error}")),
        program_flags: None,
        test_flags: None,
        source_diagnostics: Vec::new(),
        post_source_diagnostics: Vec::new(),
    })?;
    if split.is_ir_only() {
        return Err(ReconstructReferenceFailure {
            status: NormalizeStatus::HeaderOnlyRefused,
            stage: NormalizeStage::Prepare,
            reason: Some("IR-only document has no source program or test to emit".to_owned()),
            program_flags: None,
            test_flags: None,
            source_diagnostics: Vec::new(),
            post_source_diagnostics: Vec::new(),
        });
    }

    reconfigure_library_home_for_input_with_override(Some(library_home), path, true);
    let prepared =
        prepare_format_session(path, source).map_err(|diagnostic| ReconstructReferenceFailure {
            status: NormalizeStatus::Failed,
            stage: NormalizeStage::Prepare,
            reason: None,
            program_flags: split.has_program.then_some(SectionEmitFlags::NONE),
            test_flags: split.test.as_ref().map(|_| SectionEmitFlags::NONE),
            source_diagnostics: vec![record_diagnostic(&diagnostic)],
            post_source_diagnostics: Vec::new(),
        })?;
    let Some(emit_pack) = prepared.session.config.locale_pack.clone() else {
        let diag = Diagnostic::from_id_bridged_with_message(
            DiagnosticId::Unresolved,
            "format session did not resolve a source locale pack",
        )
        .with_phase(DiagnosticPhase::Lex)
        .with_file(name);
        return Err(ReconstructReferenceFailure {
            status: NormalizeStatus::Failed,
            stage: NormalizeStage::Prepare,
            reason: None,
            program_flags: split.has_program.then_some(SectionEmitFlags::NONE),
            test_flags: split.test.as_ref().map(|_| SectionEmitFlags::NONE),
            source_diagnostics: vec![record_diagnostic(&diag)],
            post_source_diagnostics: Vec::new(),
        });
    };

    let context_name = prepared.context_path.display().to_string();
    let mut source_diagnostics = Vec::new();
    let mut post_source_diagnostics = Vec::new();

    let (raw_program, program_flags) = if split.has_program {
        let staged = reemit_faber_staged(&prepared.session, &emit_pack, &context_name, source);
        let flags = SectionEmitFlags {
            analysis_ran: staged.analysis_ran,
            generator_invoked: staged.generator_invoked,
            reanalysis_ran: staged.reanalysis_ran,
            reanalysis_passed: staged.reanalysis_passed,
        };
        if !(staged.success() && flags.all_passed()) {
            return Err(ReconstructReferenceFailure {
                status: NormalizeStatus::Failed,
                stage: NormalizeStage::from(staged.stage),
                reason: None,
                program_flags: Some(flags),
                test_flags: None,
                source_diagnostics: staged
                    .source_diagnostics
                    .iter()
                    .map(record_diagnostic)
                    .collect(),
                post_source_diagnostics: staged
                    .post_source_diagnostics
                    .iter()
                    .map(record_diagnostic)
                    .collect(),
            });
        }
        source_diagnostics.extend(staged.source_diagnostics.iter().map(record_diagnostic));
        post_source_diagnostics
            .extend(staged.post_source_diagnostics.iter().map(record_diagnostic));
        (staged.output.map(|output| output.code), Some(flags))
    } else {
        (None, None)
    };

    let (raw_test, test_flags) = if split.test.is_some() {
        let Some(staged) =
            reemit_faber_test_section_staged(&prepared.session, &emit_pack, &context_name, source)
        else {
            return Err(ReconstructReferenceFailure {
                status: NormalizeStatus::InvalidSections,
                stage: NormalizeStage::Reconstruct,
                reason: Some(format!(
                    "{name}: expected `+++ faber test` section disappeared during re-emission"
                )),
                program_flags,
                test_flags: Some(SectionEmitFlags::NONE),
                source_diagnostics,
                post_source_diagnostics,
            });
        };
        let flags = SectionEmitFlags {
            analysis_ran: staged.analysis_ran,
            generator_invoked: staged.generator_invoked,
            reanalysis_ran: staged.reanalysis_ran,
            reanalysis_passed: staged.reanalysis_passed,
        };
        if !(staged.success() && flags.all_passed()) {
            return Err(ReconstructReferenceFailure {
                status: NormalizeStatus::Failed,
                stage: NormalizeStage::from(staged.stage),
                reason: None,
                program_flags,
                test_flags: Some(flags),
                source_diagnostics: staged
                    .source_diagnostics
                    .iter()
                    .map(record_diagnostic)
                    .collect(),
                post_source_diagnostics: staged
                    .post_source_diagnostics
                    .iter()
                    .map(record_diagnostic)
                    .collect(),
            });
        }
        source_diagnostics.extend(staged.source_diagnostics.iter().map(record_diagnostic));
        post_source_diagnostics
            .extend(staged.post_source_diagnostics.iter().map(record_diagnostic));
        (staged.output.map(|output| output.code), Some(flags))
    } else {
        (None, None)
    };

    match reconstruct_document_for_batch(path, source, raw_program.as_deref(), raw_test.as_deref())
    {
        Ok(assembled) => Ok(ReconstructedReference {
            raw_program,
            raw_test,
            reconstructed: assembled.document,
            program_flags,
            test_flags,
            warnings: assembled.warnings.iter().map(record_diagnostic).collect(),
            unknown_sections: assembled.unknown_sections,
            source_diagnostics,
            post_source_diagnostics,
        }),
        Err(BatchReconstructError::InvalidSections { reason })
        | Err(BatchReconstructError::MissingSection { reason, .. })
        | Err(BatchReconstructError::MissingEmittedBody { reason, .. }) => {
            Err(ReconstructReferenceFailure {
                status: NormalizeStatus::InvalidSections,
                stage: NormalizeStage::Reconstruct,
                reason: Some(reason),
                program_flags,
                test_flags,
                source_diagnostics,
                post_source_diagnostics,
            })
        }
        Err(BatchReconstructError::ProtectedContent {
            reason,
            diagnostics,
        }) => Err(ReconstructReferenceFailure {
            status: NormalizeStatus::ProtectedContent,
            stage: NormalizeStage::Reconstruct,
            reason: Some(reason),
            program_flags,
            test_flags,
            source_diagnostics: diagnostics.iter().map(record_diagnostic).collect(),
            post_source_diagnostics,
        }),
    }
}

/// Run end-to-end section emission, document reconstruction `R`, and frozen canonicalization
/// `canonical(R)` across `suite`, optionally narrowed to `case_filter`.
///
/// # Errors
///
/// Fails closed if `suite` or `library_home` cannot be resolved, inventory discovery fails,
/// any case path escapes its expected root, or duplicate rows are produced.
pub fn run_normalize(
    suite: &Path,
    case_filter: Option<&Path>,
    library_home: Option<&Path>,
) -> Result<NormalizeOutput, String> {
    let suite_abs = fs::canonicalize(suite)
        .map_err(|error| format!("cannot resolve suite {}: {error}", suite.display()))?;
    let repo_root = find_repo_root(&suite_abs);
    let library_home_abs = resolve_library_home(repo_root.as_deref(), library_home)?;
    let library_home_label =
        display_relative_path(&library_home_abs, repo_root.as_deref(), &suite_abs);

    let inventory = run_inventory(&suite_abs, case_filter)?;
    let cases_root_abs = resolve_cases_root(&suite_abs)?;

    let mut entries = Vec::with_capacity(inventory.entries.len());
    let mut blobs = BTreeMap::new();
    let mut seen_paths = BTreeSet::new();

    for inv in &inventory.entries {
        if !seen_paths.insert(inv.path.as_str()) {
            return Err(format!("duplicate normalize path detected: {}", inv.path));
        }
        let (entry, row_blobs) = normalize_single_entry(
            inv,
            repo_root.as_deref(),
            &cases_root_abs,
            &library_home_abs,
        )?;
        for (rel, bytes) in row_blobs {
            blobs.entry(rel).or_insert(bytes);
        }
        entries.push(entry);
    }

    entries.sort_by(|left, right| left.path.cmp(&right.path));

    let mut counts_by_status = BTreeMap::new();
    let mut counts_by_stage = BTreeMap::new();
    let mut counts_by_locale = BTreeMap::new();
    let mut test_only_normalized_count = 0usize;
    let mut mixed_test_normalized_count = 0usize;

    for entry in &entries {
        *counts_by_status
            .entry(entry.status.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_stage
            .entry(entry.stage.as_str().to_owned())
            .or_insert(0) += 1;
        *counts_by_locale.entry(entry.locale.clone()).or_insert(0) += 1;
        if entry.status == NormalizeStatus::Normalized {
            if entry.test_only {
                test_only_normalized_count += 1;
            } else if entry.has_program && entry.has_test_section {
                mixed_test_normalized_count += 1;
            }
        }
    }

    let summary = NormalizeSummary {
        schema: NORMALIZE_SCHEMA_VERSION,
        suite: inventory.reconciliation.suite,
        case_filter: inventory.reconciliation.case_filter,
        library_home: library_home_label,
        canonical_style: CANONICAL_STYLE_LABEL.to_owned(),
        total_count: entries.len(),
        counts_by_status,
        counts_by_stage,
        counts_by_locale,
        test_only_normalized_count,
        mixed_test_normalized_count,
    };

    Ok(NormalizeOutput {
        entries,
        summary,
        blobs,
    })
}

/// Write `blobs/`, `normalize.jsonl`, and `normalize_summary.json` into `out_dir`, verifying
/// every written row with [`verify_normalize_row_integrity`].
///
/// # Errors
///
/// Fails closed if directory creation, blob/JSONL/summary writes, or integrity checks fail.
pub fn write_normalize_outputs(out_dir: &Path, output: &NormalizeOutput) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| {
        format!(
            "cannot create output directory {}: {error}",
            out_dir.display()
        )
    })?;

    for (rel_blob, bytes) in &output.blobs {
        let blob_path = out_dir.join(rel_blob);
        if let Some(parent) = blob_path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!("cannot create blob directory {}: {error}", parent.display())
            })?;
        }
        if blob_path.exists() {
            let existing = fs::read(&blob_path).map_err(|error| {
                format!("cannot read existing blob {}: {error}", blob_path.display())
            })?;
            if existing != *bytes {
                return Err(format!(
                    "content-addressed blob collision at {}",
                    blob_path.display()
                ));
            }
        } else {
            fs::write(&blob_path, bytes)
                .map_err(|error| format!("cannot write blob {}: {error}", blob_path.display()))?;
        }
    }

    for entry in &output.entries {
        verify_normalize_row_integrity(entry, out_dir)?;
    }

    let mut jsonl = String::new();
    for entry in &output.entries {
        let line = serde_json::to_string(entry).map_err(|error| {
            format!("failed to serialize normalize row {}: {error}", entry.path)
        })?;
        jsonl.push_str(&line);
        jsonl.push('\n');
    }
    let jsonl_path = out_dir.join("normalize.jsonl");
    fs::write(&jsonl_path, jsonl)
        .map_err(|error| format!("cannot write {}: {error}", jsonl_path.display()))?;

    let mut summary_json = serde_json::to_string_pretty(&output.summary)
        .map_err(|error| format!("failed to serialize normalize summary: {error}"))?;
    summary_json.push('\n');
    let summary_path = out_dir.join("normalize_summary.json");
    fs::write(&summary_path, summary_json)
        .map_err(|error| format!("cannot write {}: {error}", summary_path.display()))?;

    Ok(())
}

/// Verify anti-cheat and structural invariants for one [`NormalizeEntry`] and its backing blobs.
///
/// # Errors
///
/// Returns a descriptive error naming the violated invariant and case path.
pub fn verify_normalize_row_integrity(
    entry: &NormalizeEntry,
    out_dir: &Path,
) -> Result<(), String> {
    if entry.schema != NORMALIZE_SCHEMA_VERSION {
        return Err(format!(
            "{}: unexpected schema version {} (expected {NORMALIZE_SCHEMA_VERSION})",
            entry.path, entry.schema
        ));
    }
    if entry.canonical_style != CANONICAL_STYLE_LABEL {
        return Err(format!(
            "{}: unexpected canonical_style '{}' (expected '{CANONICAL_STYLE_LABEL}')",
            entry.path, entry.canonical_style
        ));
    }

    match entry.status {
        NormalizeStatus::Normalized => {
            if entry.stage != NormalizeStage::Complete {
                return Err(format!(
                    "{}: normalized row must have stage complete, got {}",
                    entry.path,
                    entry.stage.as_str()
                ));
            }
            if entry
                .source_diagnostics
                .iter()
                .chain(entry.post_source_diagnostics.iter())
                .any(|diag| diag.severity == "error")
            {
                return Err(format!(
                    "{}: normalized row must not carry error diagnostics",
                    entry.path
                ));
            }
            if entry.has_program {
                let flags = entry.program_flags.ok_or_else(|| {
                    format!(
                        "{}: normalized program row missing program_flags",
                        entry.path
                    )
                })?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: normalized program row has incomplete program_flags",
                        entry.path
                    ));
                }
                if !entry.canonical_program_reemitted {
                    return Err(format!(
                        "{}: normalized program row missing canonical_program_reemitted=true",
                        entry.path
                    ));
                }
                let raw_prog = entry.raw_program.as_ref().ok_or_else(|| {
                    format!(
                        "{}: normalized program row missing raw_program blob",
                        entry.path
                    )
                })?;
                verify_blob_ref(&entry.path, "raw_program", raw_prog, out_dir)?;
            } else if entry.raw_program.is_some() || entry.canonical_program_reemitted {
                return Err(format!(
                    "{}: non-program row must not carry raw_program or canonical_program_reemitted",
                    entry.path
                ));
            }
            if entry.has_test_section {
                let flags = entry.test_flags.ok_or_else(|| {
                    format!("{}: normalized test row missing test_flags", entry.path)
                })?;
                if !flags.all_passed() {
                    return Err(format!(
                        "{}: normalized test row has incomplete test_flags",
                        entry.path
                    ));
                }
                if !entry.canonical_test_reemitted {
                    return Err(format!(
                        "{}: normalized test row missing canonical_test_reemitted=true",
                        entry.path
                    ));
                }
                let raw_test = entry.raw_test.as_ref().ok_or_else(|| {
                    format!("{}: normalized test row missing raw_test blob", entry.path)
                })?;
                verify_blob_ref(&entry.path, "raw_test", raw_test, out_dir)?;
            } else if entry.raw_test.is_some() || entry.canonical_test_reemitted {
                return Err(format!(
                    "{}: non-test row must not carry raw_test or canonical_test_reemitted",
                    entry.path
                ));
            }
            let reconstructed = entry.reconstructed.as_ref().ok_or_else(|| {
                format!("{}: normalized row missing reconstructed blob", entry.path)
            })?;
            verify_blob_ref(&entry.path, "reconstructed", reconstructed, out_dir)?;
            let canonical = entry
                .canonical
                .as_ref()
                .ok_or_else(|| format!("{}: normalized row missing canonical blob", entry.path))?;
            verify_blob_ref(&entry.path, "canonical", canonical, out_dir)?;
            Ok(())
        }
        NormalizeStatus::HeaderOnlyRefused
        | NormalizeStatus::RecoveryRefused
        | NormalizeStatus::InvalidSections
        | NormalizeStatus::ProtectedContent
        | NormalizeStatus::Failed => {
            if entry.stage == NormalizeStage::Complete {
                return Err(format!(
                    "{}: non-normalized row must not have stage complete",
                    entry.path
                ));
            }
            if entry.canonical.is_some()
                || entry.canonical_program_reemitted
                || entry.canonical_test_reemitted
            {
                return Err(format!(
                    "{}: non-normalized row must not carry canonical output payload",
                    entry.path
                ));
            }
            Ok(())
        }
    }
}

fn normalize_single_entry(
    inv: &InventoryEntry,
    repo_root: Option<&Path>,
    cases_root_abs: &Path,
    library_home_abs: &Path,
) -> Result<(NormalizeEntry, Vec<(String, Vec<u8>)>), String> {
    let canonical_path = resolve_entry_path(inv, repo_root, cases_root_abs)?;
    let raw_bytes = match fs::read(&canonical_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Ok((
                failed_io_entry(
                    inv,
                    format!("cannot read {}: {error}", canonical_path.display()),
                ),
                Vec::new(),
            ));
        }
    };
    let source = match String::from_utf8(raw_bytes) {
        Ok(text) => text,
        Err(error) => {
            return Ok((
                failed_io_entry(inv, format!("file is not valid UTF-8: {error}")),
                Vec::new(),
            ));
        }
    };

    let reconstructed =
        match emit_reference_sections_and_reconstruct(&canonical_path, &source, library_home_abs) {
            Ok(reconstructed) => reconstructed,
            Err(failure) => {
                return Ok((
                    NormalizeEntry {
                        schema: NORMALIZE_SCHEMA_VERSION,
                        path: inv.path.clone(),
                        case_id: inv.case_id.clone(),
                        input_sha256: inv.input_sha256.clone(),
                        locale: inv.locale.clone(),
                        canonical_style: CANONICAL_STYLE_LABEL.to_owned(),
                        has_program: inv.has_program,
                        has_test_section: inv.has_test_section,
                        test_only: inv.test_only,
                        status: failure.status,
                        stage: failure.stage,
                        reason: failure.reason,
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
                        source_diagnostics: failure.source_diagnostics,
                        post_source_diagnostics: failure.post_source_diagnostics,
                    },
                    Vec::new(),
                ));
            }
        };

    let mut row_blobs = Vec::new();
    let raw_program_ref = reconstructed
        .raw_program
        .as_deref()
        .map(|text| push_blob(&mut row_blobs, text));
    let raw_test_ref = reconstructed
        .raw_test
        .as_deref()
        .map(|text| push_blob(&mut row_blobs, text));
    let reconstructed_ref = push_blob(&mut row_blobs, &reconstructed.reconstructed);

    let canonical = match canonicalize_document(
        &canonical_path,
        &reconstructed.reconstructed,
        library_home_abs,
    ) {
        Ok(canonical) => canonical,
        Err(failure) => {
            let mut source_diagnostics = reconstructed.source_diagnostics;
            source_diagnostics.extend(failure.source_diagnostics);
            let mut post_source_diagnostics = reconstructed.post_source_diagnostics;
            post_source_diagnostics.extend(failure.post_source_diagnostics);
            let mut unknown_sections = reconstructed.unknown_sections;
            unknown_sections.sort();
            unknown_sections.dedup();
            return Ok((
                NormalizeEntry {
                    schema: NORMALIZE_SCHEMA_VERSION,
                    path: inv.path.clone(),
                    case_id: inv.case_id.clone(),
                    input_sha256: inv.input_sha256.clone(),
                    locale: inv.locale.clone(),
                    canonical_style: CANONICAL_STYLE_LABEL.to_owned(),
                    has_program: inv.has_program,
                    has_test_section: inv.has_test_section,
                    test_only: inv.test_only,
                    status: failure.status,
                    stage: failure.stage,
                    reason: failure.reason,
                    program_flags: reconstructed.program_flags,
                    test_flags: reconstructed.test_flags,
                    raw_program: raw_program_ref,
                    raw_test: raw_test_ref,
                    reconstructed: Some(reconstructed_ref),
                    canonical: None,
                    canonical_program_reemitted: false,
                    canonical_test_reemitted: false,
                    section_warnings: reconstructed.warnings,
                    unknown_sections,
                    source_diagnostics,
                    post_source_diagnostics,
                },
                row_blobs,
            ));
        }
    };

    let canonical_ref = push_blob(&mut row_blobs, &canonical.document);
    let mut section_warnings = reconstructed.warnings;
    section_warnings.extend(canonical.warnings);
    let mut unknown_sections = reconstructed.unknown_sections;
    unknown_sections.extend(canonical.unknown_sections);
    unknown_sections.sort();
    unknown_sections.dedup();
    let mut source_diagnostics = reconstructed.source_diagnostics;
    source_diagnostics.extend(canonical.source_diagnostics);
    let mut post_source_diagnostics = reconstructed.post_source_diagnostics;
    post_source_diagnostics.extend(canonical.post_source_diagnostics);

    Ok((
        NormalizeEntry {
            schema: NORMALIZE_SCHEMA_VERSION,
            path: inv.path.clone(),
            case_id: inv.case_id.clone(),
            input_sha256: inv.input_sha256.clone(),
            locale: inv.locale.clone(),
            canonical_style: CANONICAL_STYLE_LABEL.to_owned(),
            has_program: inv.has_program,
            has_test_section: inv.has_test_section,
            test_only: inv.test_only,
            status: NormalizeStatus::Normalized,
            stage: NormalizeStage::Complete,
            reason: None,
            program_flags: reconstructed.program_flags,
            test_flags: reconstructed.test_flags,
            raw_program: raw_program_ref,
            raw_test: raw_test_ref,
            reconstructed: Some(reconstructed_ref),
            canonical: Some(canonical_ref),
            canonical_program_reemitted: canonical.program_reemitted,
            canonical_test_reemitted: canonical.test_reemitted,
            section_warnings,
            unknown_sections,
            source_diagnostics,
            post_source_diagnostics,
        },
        row_blobs,
    ))
}

pub(crate) fn push_blob(blobs: &mut Vec<(String, Vec<u8>)>, content: &str) -> BlobRef {
    let bytes = content.as_bytes().to_vec();
    let sha256 = handroll::sha256_hex(&bytes);
    let byte_len = bytes.len();
    let blob = blob_relative_path(&sha256);
    blobs.push((blob.clone(), bytes));
    BlobRef {
        sha256,
        bytes: byte_len,
        blob,
    }
}

pub(crate) fn verify_blob_ref(
    case_path: &str,
    label: &str,
    blob_ref: &BlobRef,
    out_dir: &Path,
) -> Result<(), String> {
    if !is_sha256_hex(&blob_ref.sha256) {
        return Err(format!(
            "{case_path}: {label} has invalid sha256 '{}'",
            blob_ref.sha256
        ));
    }
    let expected_rel = blob_relative_path(&blob_ref.sha256);
    if blob_ref.blob != expected_rel {
        return Err(format!(
            "{case_path}: {label} blob path '{}' does not match canonical '{expected_rel}'",
            blob_ref.blob
        ));
    }
    let blob_path = out_dir.join(&blob_ref.blob);
    let bytes = fs::read(&blob_path).map_err(|error| {
        format!(
            "{case_path}: cannot read {label} blob {}: {error}",
            blob_path.display()
        )
    })?;
    std::str::from_utf8(&bytes).map_err(|error| {
        format!(
            "{case_path}: {label} blob {} is not valid UTF-8: {error}",
            blob_path.display()
        )
    })?;
    if bytes.len() != blob_ref.bytes {
        return Err(format!(
            "{case_path}: {label} blob length {} does not match recorded {}",
            bytes.len(),
            blob_ref.bytes
        ));
    }
    let actual_sha = handroll::sha256_hex(&bytes);
    if actual_sha != blob_ref.sha256 {
        return Err(format!(
            "{case_path}: {label} blob sha256 {actual_sha} does not match recorded {}",
            blob_ref.sha256
        ));
    }
    Ok(())
}

fn failed_io_entry(inv: &InventoryEntry, message: String) -> NormalizeEntry {
    let diag = Diagnostic::from_id_bridged_with_message(DiagnosticId::Unresolved, message.clone())
        .with_phase(DiagnosticPhase::Lex)
        .with_file(inv.path.clone());
    NormalizeEntry {
        schema: NORMALIZE_SCHEMA_VERSION,
        path: inv.path.clone(),
        case_id: inv.case_id.clone(),
        input_sha256: inv.input_sha256.clone(),
        locale: inv.locale.clone(),
        canonical_style: CANONICAL_STYLE_LABEL.to_owned(),
        has_program: inv.has_program,
        has_test_section: inv.has_test_section,
        test_only: inv.test_only,
        status: NormalizeStatus::Failed,
        stage: NormalizeStage::Io,
        reason: Some(message),
        program_flags: None,
        test_flags: None,
        raw_program: None,
        raw_test: None,
        reconstructed: None,
        canonical: None,
        canonical_program_reemitted: false,
        canonical_test_reemitted: false,
        section_warnings: Vec::new(),
        unknown_sections: Vec::new(),
        source_diagnostics: vec![record_diagnostic(&diag)],
        post_source_diagnostics: Vec::new(),
    }
}

fn record_diagnostic(diagnostic: &Diagnostic) -> RecordedDiagnostic {
    let severity = match diagnostic.severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "info",
    }
    .to_owned();
    let args = diagnostic
        .args
        .iter()
        .map(|arg| RecordedDiagnosticArg {
            name: arg.name.to_owned(),
            value: arg.value.clone(),
        })
        .collect();
    let span = diagnostic.span.map(|span| RecordedSpan {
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

fn blob_relative_path(sha256: &str) -> String {
    let prefix = sha256.get(..2).unwrap_or("00");
    format!("blobs/sha256/{prefix}/{sha256}.fab")
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn resolve_library_home(
    repo_root: Option<&Path>,
    override_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let candidate = if let Some(dir) = override_dir {
        dir.to_path_buf()
    } else if let Some(root) = repo_root {
        root.join("native")
    } else {
        return Err(
            "cannot infer default library home without enclosing Git repository root; pass --library-home"
                .to_owned(),
        );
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

fn resolve_cases_root(suite_abs: &Path) -> Result<PathBuf, String> {
    let manifest = crate::read_suite_manifest(suite_abs).map_err(|error| error.message)?;
    fs::canonicalize(suite_abs.join(&manifest.cases_dir)).map_err(|error| {
        format!(
            "cannot resolve cases_dir {}: {error}",
            manifest.cases_dir.display()
        )
    })
}

fn resolve_entry_path(
    inv: &InventoryEntry,
    repo_root: Option<&Path>,
    cases_root_abs: &Path,
) -> Result<PathBuf, String> {
    let base = repo_root.unwrap_or(cases_root_abs);
    let candidate = base.join(&inv.path);
    let canonical = fs::canonicalize(&candidate).map_err(|error| {
        format!(
            "{}: cannot resolve input {}: {error}",
            inv.case_id,
            candidate.display()
        )
    })?;
    if !canonical.starts_with(cases_root_abs) {
        return Err(format!(
            "{}: resolved input escapes cases root: {}",
            inv.case_id,
            canonical.display()
        ));
    }
    if !canonical.is_file() {
        return Err(format!(
            "{}: resolved input is not a regular file: {}",
            inv.case_id,
            canonical.display()
        ));
    }
    Ok(canonical)
}

fn find_repo_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join(".git").exists())
        .map(Path::to_path_buf)
}

fn display_relative_path(path: &Path, repo_root: Option<&Path>, fallback_root: &Path) -> String {
    if let Some(root) = repo_root
        && let Ok(relative) = path.strip_prefix(root)
    {
        return slash_path(relative);
    }
    if let Ok(relative) = path.strip_prefix(fallback_root) {
        return slash_path(relative);
    }
    slash_path(path)
}

fn slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}
