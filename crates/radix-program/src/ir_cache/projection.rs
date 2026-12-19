//! Reversible source-projection contract and byte-exact merge/strip primitives for cached IR
//! sections inside `.fab` documents.
//!
//! Public `.fab` files frame sections with whole-line `+++` markers parsed by
//! `radix_module::driver::split_frontmatter`. Semantic tree round trips cannot reconstruct
//! arbitrary authored bytes (line endings, whitespace, comments, bare legacy headers, or missing
//! final newlines). This module defines when exporting and stripping cached `+++ sexp <tier>`
//! sections can restore the **byte-for-byte identical** original document:
//!
//! - **Exact original-byte retention:** [`OriginalDocumentSlice`] records raw byte ranges, line
//!   ending style, trailing newline presence, preserved non-IR sections, existing IR sections, and
//!   optional signature trailers. [`ReversalMetadata`] retains minimal non-overlapping
//!   [`ByteEditRecord`] patches (including replaced section bytes under
//!   [`OriginalBytesRetention::ReplacedAndBoundary`] or a full copy under
//!   [`OriginalBytesRetention::FullOriginal`]).
//! - **Why metadata is required for exact inverse:** Under Faber's visual blank-line separator
//!   rule for `+++ sexp` sections, a document lacking a final newline (`"main {}"`) and one ending
//!   with a single newline (`"main {}\n"`) both produce `"main {}\n\n+++ sexp hir\n..."`. Without
//!   [`ReversalMetadata`], stripping cannot distinguish those two inputs or restore a previously
//!   replaced section verbatim, so [`strip_cached_sections`] fails closed with
//!   [`ProjectionRefusalReason::InsufficientOriginBytesForExactInverse`].
//! - **Three independent integrity surfaces ([`ProjectionIntegritySurface`]):**
//!   1. [`ProjectionIntegritySurface::DualFreshnessStamp`] — input-derived freshness stamp on
//!      `+++ sexp <tier> sha256:<hex>` in dual documents (authored source plus direct imported
//!      interface digests). Not a hash of the section payload and not a document signature.
//!   2. [`ProjectionIntegritySurface::IrOnlyPayloadDigest`] — SHA-256 over the exact UTF-8 payload
//!      bytes in an IR-only document. Not source freshness and not a document signature.
//!   3. [`ProjectionIntegritySurface::WholeDocumentSignature`] — terminal repeatable
//!      `+++ signature <alg> <hash>:<hex>` trailer covering the exact unsigned prefix bytes
//!      (including line endings and trailing newline presence) via the Single-EOL Separator Law.
//!      An old signature is **never** carried onto modified bytes.
//! - **Internal tier boundary:** [`ArtifactTier::Iface`] is an internal local-store tier with no
//!   public `.fab` section marker and is explicitly refused with
//!   [`ProjectionRefusalReason::InternalTierNotPublic`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use radix_module::driver::{
    FrontmatterError, SexpIrKind, SplitFrontmatter, section_marker_lines, section_rank,
    split_frontmatter,
};
use serde::{Deserialize, Serialize};

use super::{ArtifactTier, Sha256Hex};

/// Schema version for [`ReversalMetadata`] and projection contract records.
pub const PROJECTION_SCHEMA_VERSION: u32 = 1;

/// Canonical rank reserved for terminal `+++ signature` trailers (strictly after `lean proof`).
pub const SIGNATURE_SECTION_RANK: u8 = 15;

const UTF8_BOM: &str = "\u{FEFF}";
const SIGNATURE_PREFIX: &str = "+++ signature";
const BARE_MARKER: &str = "+++";

/// Half-open byte range `[start, end)` addressing a document verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByteRange {
    /// Inclusive starting byte offset.
    pub start: usize,
    /// Exclusive ending byte offset.
    pub end: usize,
}

impl ByteRange {
    /// Construct a byte range from inclusive `start` and exclusive `end`.
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Number of bytes addressed by this range.
    #[must_use]
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Whether this range addresses zero bytes.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

/// Physical line-ending style observed in a source document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineEndingStyle {
    /// No newline bytes present in the document.
    None,
    /// Exclusively `\n` line endings.
    Lf,
    /// Exclusively `\r\n` line endings.
    Crlf,
    /// Both `\n` and `\r\n` (or lone `\r`) appear in the document.
    Mixed,
}

impl LineEndingStyle {
    /// Classify the line endings present in `source`.
    #[must_use]
    pub fn detect(source: &str) -> Self {
        let bytes = source.as_bytes();
        let mut saw_lf = false;
        let mut saw_crlf = false;
        let mut saw_lone_cr = false;
        let mut index = 0;
        while index < bytes.len() {
            match bytes[index] {
                b'\r' => {
                    if bytes.get(index + 1) == Some(&b'\n') {
                        saw_crlf = true;
                        index += 2;
                    } else {
                        saw_lone_cr = true;
                        index += 1;
                    }
                }
                b'\n' => {
                    saw_lf = true;
                    index += 1;
                }
                _ => {
                    index += 1;
                }
            }
        }
        match (saw_lf, saw_crlf, saw_lone_cr) {
            (false, false, false) => Self::None,
            (true, false, false) => Self::Lf,
            (false, true, false) => Self::Crlf,
            _ => Self::Mixed,
        }
    }

    /// Preferred separator EOL for newly emitted markers/blank lines.
    ///
    /// Uses `\r\n` when the document is pure CRLF; otherwise uses `\n`.
    #[must_use]
    pub const fn inserted_eol(self) -> &'static str {
        match self {
            Self::Crlf => "\r\n",
            Self::None | Self::Lf | Self::Mixed => "\n",
        }
    }
}

/// The three independent integrity surfaces carried by `.fab` documents and IR cache exports.
///
/// None of these surfaces substitutes for either of the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionIntegritySurface {
    /// Input-derived freshness stamp (`+++ sexp <tier> sha256:<hex>` on dual documents).
    ///
    /// Derived from the authored body and direct imported interface digests. Does **not** hash the
    /// S-expression payload bytes and does **not** authenticate the file.
    DualFreshnessStamp,
    /// Payload byte digest (`+++ sexp <tier> sha256:<hex>` on IR-only documents).
    ///
    /// SHA-256 over the exact UTF-8 payload bytes inside the section. Does **not** establish source
    /// freshness or signer authenticity.
    IrOnlyPayloadDigest,
    /// Whole-document signature trailer (`+++ signature <alg> <digest_alg>:<hex>`).
    ///
    /// Covers the exact raw bytes of the unsigned document prefix (including line endings and
    /// trailing newline presence). Never carried onto modified bytes.
    WholeDocumentSignature,
}

impl ProjectionIntegritySurface {
    /// Stable lowercase identifier for diagnostics and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DualFreshnessStamp => "dual_freshness_stamp",
            Self::IrOnlyPayloadDigest => "ir_only_payload_digest",
            Self::WholeDocumentSignature => "whole_document_signature",
        }
    }
}

/// Whether a projection targets a dual authored+IR document or a source-less IR-only document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DualExportBoundary {
    /// Document carries authored Faber program/test source alongside optional cached IR sections.
    ///
    /// Marker digests on `+++ sexp <tier> sha256:<hex>` carry [`ProjectionIntegritySurface::DualFreshnessStamp`].
    DualWithAuthoredSource,
    /// Document carries IR sections only (no authored program or test section).
    ///
    /// Marker digests on `+++ sexp <tier> sha256:<hex>` carry [`ProjectionIntegritySurface::IrOnlyPayloadDigest`].
    IrOnlyDocument,
}

/// How much original-byte state [`merge_cached_sections`] retains in [`ReversalMetadata`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OriginalBytesRetention {
    /// Retain no reversal patches; exact inversion is impossible after any mutation.
    None,
    /// Retain insertion/separator/synthesized-newline boundaries, but omit replaced section bytes.
    ///
    /// Pure insertions remain exactly reversible; replacing an existing section or stripping a
    /// signature trailer is refused when `require_exact_inverse` is enabled.
    BoundaryOnly,
    /// Retain minimal non-overlapping edit patches, including exact replaced original bytes.
    ReplacedAndBoundary,
    /// Retain minimal edit patches plus a full verbatim snapshot of the original bytes.
    FullOriginal,
}

/// Policy controlling how legacy bare `+++` header pairs are handled during projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BareMarkerPolicy {
    /// Preserve the exact bare `+++` header bytes verbatim (default; always reversible).
    PreserveVerbatim,
    /// Request rewriting bare `+++` to labelled `+++ toml` / `+++ faber` markers.
    ///
    /// Refused unless original prefix bytes are retained verbatim.
    RewriteToLabelled,
}

/// Policy controlling how signed input documents are handled during projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignedInputPolicy {
    /// Refuse projecting into any document carrying a `+++ signature` trailer (default).
    Refuse,
    /// Refuse only in-place mutation; allow writing a separate **unsigned** out-of-place copy.
    ///
    /// The old signature is **never** re-attached to modified bytes.
    AllowUnsignedOutOfPlaceCopy,
}

/// Output placement mode for a projection request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionOutputMode {
    /// Emit a separate out-of-place document without mutating the authored input (default).
    OutOfPlace,
    /// Request mutating the authored input in place.
    ///
    /// Always refused for signed documents and refused when exact reversal bytes are not retained.
    InPlace,
}

/// Explicit projection contract governing [`merge_cached_sections`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceProjectionPlan {
    /// Expected dual vs IR-only document boundary.
    pub boundary: DualExportBoundary,
    /// How much original-byte state to retain for exact stripping.
    pub retention: OriginalBytesRetention,
    /// Output placement mode (defaults to [`ProjectionOutputMode::OutOfPlace`]).
    pub output_mode: ProjectionOutputMode,
    /// Signed input handling (defaults to [`SignedInputPolicy::Refuse`]).
    pub signed_input_policy: SignedInputPolicy,
    /// Legacy bare `+++` header handling (defaults to [`BareMarkerPolicy::PreserveVerbatim`]).
    pub bare_marker_policy: BareMarkerPolicy,
    /// Whether existing `+++ sexp <tier>` sections of the same tier may be replaced.
    pub allow_replace_existing: bool,
    /// Refuse any projection whose exact original bytes cannot be restored via
    /// [`strip_cached_sections`].
    pub require_exact_inverse: bool,
}

impl SourceProjectionPlan {
    /// Safe default plan for out-of-place dual-document cache projection with exact inversion.
    #[must_use]
    pub const fn dual_out_of_place() -> Self {
        Self {
            boundary: DualExportBoundary::DualWithAuthoredSource,
            retention: OriginalBytesRetention::ReplacedAndBoundary,
            output_mode: ProjectionOutputMode::OutOfPlace,
            signed_input_policy: SignedInputPolicy::Refuse,
            bare_marker_policy: BareMarkerPolicy::PreserveVerbatim,
            allow_replace_existing: false,
            require_exact_inverse: true,
        }
    }

    /// Safe default plan for out-of-place IR-only document projection with exact inversion.
    #[must_use]
    pub const fn ir_only_out_of_place() -> Self {
        Self {
            boundary: DualExportBoundary::IrOnlyDocument,
            retention: OriginalBytesRetention::ReplacedAndBoundary,
            output_mode: ProjectionOutputMode::OutOfPlace,
            signed_input_policy: SignedInputPolicy::Refuse,
            bare_marker_policy: BareMarkerPolicy::PreserveVerbatim,
            allow_replace_existing: false,
            require_exact_inverse: true,
        }
    }
}

impl Default for SourceProjectionPlan {
    fn default() -> Self {
        Self::dual_out_of_place()
    }
}

/// Optional marker digest attached to a projected `+++ sexp <tier>` section.
///
/// Forces callers to name the exact integrity surface claimed by `sha256:<hex>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CachedSectionDigest {
    /// Bare `+++ sexp <tier>` marker making neither a freshness nor payload-digest claim.
    Unstamped,
    /// Input-derived freshness stamp for dual documents ([`ProjectionIntegritySurface::DualFreshnessStamp`]).
    DualFreshness {
        /// Lowercase 64-character SHA-256 hex stamp.
        stamp: Sha256Hex,
    },
    /// Payload byte digest for IR-only documents ([`ProjectionIntegritySurface::IrOnlyPayloadDigest`]).
    IrOnlyPayload {
        /// Lowercase 64-character SHA-256 hex digest over the exact written payload bytes.
        digest: Sha256Hex,
    },
}

/// One cached IR section requested for projection into a `.fab` document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedIrSectionSpec {
    /// Artifact tier to project (`iface` is explicitly refused).
    pub tier: ArtifactTier,
    /// Explicit marker digest semantics.
    pub digest: CachedSectionDigest,
    /// Verbatim S-expression payload text.
    pub payload: String,
    /// Forbidden carryover flag: attempting to carry an old signature onto changed bytes always
    /// fails closed with [`ProjectionRefusalReason::SignatureCarryoverForbidden`].
    #[serde(default)]
    pub carry_existing_signature: bool,
}

impl CachedIrSectionSpec {
    /// Construct a section spec with `carry_existing_signature = false`.
    #[must_use]
    pub const fn new(tier: ArtifactTier, digest: CachedSectionDigest, payload: String) -> Self {
        Self {
            tier,
            digest,
            payload,
            carry_existing_signature: false,
        }
    }
}

/// Metadata describing one validated terminal `+++ signature` marker line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignatureMarkerInfo {
    /// One-based physical line number of the marker.
    pub line: usize,
    /// Byte offset where the marker line begins.
    pub marker_start: usize,
    /// Signing algorithm token (for example `"ed25519"`).
    pub signing_alg: String,
    /// Digest algorithm token (for example `"sha256"`).
    pub digest_alg: String,
    /// Declared lowercase hex digest string.
    pub declared_digest_hex: String,
}

/// Exact structural summary of a terminal `+++ signature` trailer under the Single-EOL Separator
/// Law (`docs/design/document-signing-v1.md` §1.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignatureTrailerInfo {
    /// Byte offset of the first `+++ signature` marker line (`m0 > 0`).
    pub first_marker_offset: usize,
    /// Length of the single line-ending separator immediately before `m0` (`1` for LF, `2` for CRLF).
    pub separator_eol_len: usize,
    /// Exact unsigned document prefix range `[0, m0 - separator_eol_len)`.
    pub unsigned_prefix_range: ByteRange,
    /// SHA-256 hex digest computed over the exact unsigned prefix bytes.
    pub unsigned_prefix_sha256: Sha256Hex,
    /// Byte range covering the separator EOL and all terminal signature sections through EOF.
    pub trailer_range: ByteRange,
    /// All validated terminal signature markers in document order.
    pub markers: Vec<SignatureMarkerInfo>,
}

/// Preserved non-IR section range recorded in [`OriginalDocumentSlice`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreservedSectionSlice {
    /// Section format keyword (for example `"toml"`, `"text"`, `"json"`, `"license"`, `"lean"`).
    pub format: String,
    /// Subname token, or empty string when absent.
    pub name: String,
    /// One-based physical line of the section marker.
    pub line: usize,
    /// Byte range covering the section payload.
    pub content_range: ByteRange,
    /// SHA-256 hex digest of the exact payload bytes.
    pub content_sha256: Sha256Hex,
}

/// Existing `+++ sexp <tier>` section recorded in [`OriginalDocumentSlice`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExistingIrSectionSlice {
    /// Public IR tier of this section.
    pub tier: ArtifactTier,
    /// One-based physical line of the section marker.
    pub line: usize,
    /// Byte range covering the entire section from marker start through content end (excluding the
    /// single blank-line separator before a subsequent marker).
    pub section_range: ByteRange,
    /// Byte range covering only the payload bytes after the marker line ending.
    pub content_range: ByteRange,
    /// Optional `sha256:` hex digest declared on the marker line.
    pub marker_digest: Option<Sha256Hex>,
    /// SHA-256 hex digest of the exact payload bytes.
    pub content_sha256: Sha256Hex,
}

/// Exact byte-preservation record describing an original `.fab` document before projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OriginalDocumentSlice {
    /// Total length in bytes of the original document.
    pub byte_len: usize,
    /// SHA-256 hex digest of the complete original document bytes.
    pub sha256: Sha256Hex,
    /// Physical line-ending style detected across the original document.
    pub line_endings: LineEndingStyle,
    /// Whether the original document ended with `\n` (including `\r\n`).
    pub has_trailing_newline: bool,
    /// Whether the document started with a `#!...` shebang line.
    pub has_shebang: bool,
    /// Whether the document opened with a legacy bare `+++` header pair.
    pub has_legacy_bare_header: bool,
    /// Byte range of the shebang line when present.
    pub shebang_range: Option<ByteRange>,
    /// Byte range of the authored program slice when a program is present.
    pub program_range: Option<ByteRange>,
    /// Byte range of the `+++ faber test` payload when present.
    pub test_range: Option<ByteRange>,
    /// All non-IR auxiliary sections (preserved byte-for-byte).
    pub non_ir_sections: Vec<PreservedSectionSlice>,
    /// All existing `+++ sexp <tier>` sections present before projection.
    pub existing_ir_sections: Vec<ExistingIrSectionSlice>,
    /// Present terminal `+++ signature` trailer metadata, if any.
    pub signature_trailer: Option<SignatureTrailerInfo>,
    /// Complete verbatim copy of the original bytes when [`OriginalBytesRetention::FullOriginal`]
    /// is selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_bytes: Option<Vec<u8>>,
}

/// Kind of reversible edit applied during [`merge_cached_sections`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProjectionEditKind {
    /// Pure insertion of one or more `+++ sexp <tier>` sections without synthesizing a final
    /// newline on the original document.
    InsertedSections {
        /// Tiers inserted at this boundary, in canonical order.
        tiers: Vec<ArtifactTier>,
    },
    /// Insertion at EOF that also synthesized a final newline because the original lacked one.
    InsertedSectionsWithAddedNewline {
        /// Tiers inserted at EOF, in canonical order.
        tiers: Vec<ArtifactTier>,
    },
    /// In-place replacement of an existing `+++ sexp <tier>` section.
    ReplacedSection {
        /// Tier replaced at this span.
        tier: ArtifactTier,
    },
    /// Removal of a terminal `+++ signature` trailer while creating an unsigned out-of-place copy.
    StrippedSignatureTrailer {
        /// Number of signature markers removed.
        signature_count: usize,
    },
}

/// One non-overlapping byte edit linking an original document span to its merged document span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByteEditRecord {
    /// Start offset in the original document.
    pub original_start: usize,
    /// Number of original bytes removed/replaced at `original_start`.
    pub original_len: usize,
    /// Start offset in the merged document.
    pub merged_start: usize,
    /// Number of merged bytes emitted at `merged_start`.
    pub merged_len: usize,
    /// Exact original bytes removed/replaced (empty for pure insertions).
    pub original_bytes: Vec<u8>,
    /// Semantic reason for this edit.
    pub kind: ProjectionEditKind,
}

/// Exact inverse record produced by [`merge_cached_sections`] and consumed by
/// [`strip_cached_sections`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReversalMetadata {
    /// Schema version ([`PROJECTION_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Retention mode under which this metadata was produced.
    pub retention: OriginalBytesRetention,
    /// Exact description (and optional full snapshot) of the original document.
    pub original: OriginalDocumentSlice,
    /// Byte length of the merged document produced alongside this metadata.
    pub merged_len: usize,
    /// SHA-256 hex digest of the merged document bytes produced alongside this metadata.
    pub merged_sha256: Sha256Hex,
    /// Strictly ordered, non-overlapping edits transforming `original` into `merged`.
    pub edits: Vec<ByteEditRecord>,
    /// Whether a terminal `+++ signature` trailer was stripped for an unsigned out-of-place copy.
    pub stripped_signature_trailer: bool,
}

/// Output of a successful [`merge_cached_sections`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionOutput {
    /// Out-of-place merged `.fab` bytes.
    pub merged_bytes: Vec<u8>,
    /// Reversal metadata required to restore exact original bytes.
    pub reversal: ReversalMetadata,
    /// Integrity surface claim attached to projected `+++ sexp` sections.
    pub projected_surface: ProjectionIntegritySurface,
    /// True when the authored document carried a signature trailer that was intentionally stripped
    /// to emit an unsigned out-of-place copy (never carried onto changed bytes).
    pub stripped_signatures_from_copy: bool,
}

/// Independent status of an IR-only payload digest check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PayloadDigestCheck {
    /// Section has no `sha256:` marker digest.
    Unstamped,
    /// Declared digest matches SHA-256 over the exact section payload bytes.
    Matches {
        /// Verified SHA-256 hex digest.
        digest: Sha256Hex,
    },
    /// Declared digest does not match SHA-256 over the exact section payload bytes.
    Mismatch {
        /// Digest declared on the marker.
        declared: Sha256Hex,
        /// Digest recomputed from the payload bytes.
        actual: Sha256Hex,
    },
}

/// Independent status of a dual-document freshness stamp check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FreshnessStampCheck {
    /// Document is IR-only; dual freshness does not apply.
    NotApplicableToIrOnly,
    /// Section has no `sha256:` marker stamp.
    Unstamped,
    /// Declared stamp equals the caller-computed freshness stamp.
    Matches {
        /// Verified freshness stamp.
        stamp: Sha256Hex,
    },
    /// Declared stamp differs from the caller-computed freshness stamp.
    Mismatch {
        /// Stamp declared on the marker.
        declared: Sha256Hex,
        /// Caller-computed freshness stamp for the current inputs.
        actual: Sha256Hex,
    },
}

/// Independent structural status of a whole-document signature trailer check.
///
/// A matching prefix digest checks byte binding only — cryptographic Ed25519 verification and
/// external trust policy evaluation remain separate stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignatureTrailerCheck {
    /// Document carries no `+++ signature` trailer.
    Unsigned,
    /// All `sha256` signature markers declare the exact SHA-256 of the unsigned prefix bytes.
    ///
    /// Does **not** imply cryptographic validity or trust-store authorization.
    PrefixDigestMatches {
        /// Verified SHA-256 of the unsigned prefix bytes.
        unsigned_prefix_sha256: Sha256Hex,
        /// Number of terminal signature markers inspected.
        signature_count: usize,
    },
    /// At least one `sha256` signature marker disagrees with the unsigned prefix bytes.
    PrefixDigestMismatch {
        /// Digest declared by the mismatched marker.
        declared: String,
        /// Actual SHA-256 computed over the unsigned prefix bytes.
        actual: Sha256Hex,
        /// One-based line of the mismatched signature marker.
        line: usize,
    },
    /// A signature marker uses a digest algorithm other than `sha256`.
    UnsupportedDigestAlgorithm {
        /// Unsupported digest algorithm name.
        digest_alg: String,
        /// One-based line of the marker.
        line: usize,
    },
}

/// Separate inspection results for all three integrity surfaces on one `.fab` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegritySurfaceReport {
    /// Document boundary classification observed from scanning.
    pub boundary: DualExportBoundary,
    /// Per-tier IR-only payload digest checks (populated only for IR-only documents).
    pub ir_payload_checks: BTreeMap<ArtifactTier, PayloadDigestCheck>,
    /// Per-tier dual freshness stamp checks (populated only for dual documents).
    pub dual_freshness_checks: BTreeMap<ArtifactTier, FreshnessStampCheck>,
    /// Whole-document signature trailer prefix-digest check.
    pub signature_check: SignatureTrailerCheck,
}

/// Typed refusal reasons for reversible projection and stripping operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectionRefusalReason {
    /// Input bytes were not valid UTF-8.
    InvalidUtf8 {
        /// Byte index where decoding failed.
        valid_up_to: usize,
    },
    /// Input began with a UTF-8 byte-order mark (`U+FEFF`).
    ByteOrderMark,
    /// Refused to mutate or project a signed input document without explicit unsigned copy opt-in.
    SignedInputRefused {
        /// Number of signature markers detected in the input.
        signature_count: usize,
        /// Byte length of the unsigned prefix covered by the trailer.
        unsigned_prefix_bytes: usize,
        /// SHA-256 hex digest of the unsigned prefix bytes.
        unsigned_prefix_sha256: Sha256Hex,
    },
    /// Refused to carry an existing signature onto modified bytes.
    SignatureCarryoverForbidden,
    /// Refused in-place mutation when the plan requires out-of-place projection.
    InPlaceMutationRefused {
        /// Explanation of why in-place mutation was rejected.
        detail: String,
    },
    /// Refused public `.fab` export of an internal-only store tier (such as `iface`).
    InternalTierNotPublic {
        /// Internal tier lacking a public `.fab` marker.
        tier: ArtifactTier,
    },
    /// Refused unsupported, malformed, or ambiguous section framing.
    UnsupportedOrAmbiguousFraming {
        /// Human-readable framing diagnostic.
        detail: String,
        /// Optional one-based physical line number.
        line: Option<usize>,
    },
    /// Refused rewriting legacy bare `+++` markers without verbatim original-prefix retention.
    UnrecoverableBareMarkerRewrite {
        /// Explanation of why exact inversion cannot be guaranteed.
        detail: String,
    },
    /// Document boundary did not match the requested [`DualExportBoundary`].
    BoundaryMismatch {
        /// Expected export boundary.
        expected: DualExportBoundary,
        /// Actual boundary observed in the document.
        found: DualExportBoundary,
    },
    /// Requested section digest did not match the document's integrity surface.
    IntegritySurfaceMismatch {
        /// Tier whose digest claim mismatched.
        tier: ArtifactTier,
        /// Surface expected for this document boundary.
        expected: ProjectionIntegritySurface,
        /// Surface actually supplied on the section spec.
        found: ProjectionIntegritySurface,
    },
    /// Declared IR-only payload digest did not equal SHA-256 of the written payload bytes.
    PayloadDigestMismatch {
        /// Tier with mismatched payload digest.
        tier: ArtifactTier,
        /// Declared digest hex.
        declared: Sha256Hex,
        /// Actual SHA-256 of the written payload bytes.
        actual: Sha256Hex,
    },
    /// Two projected section specs targeted the same tier.
    DuplicateTargetSection {
        /// Conflicting tier.
        tier: ArtifactTier,
    },
    /// Section payload was empty or contained only whitespace.
    EmptySectionPayload {
        /// Tier with empty payload.
        tier: ArtifactTier,
    },
    /// Existing `+++ sexp <tier>` section present and replacement was not enabled.
    ExistingSectionReplacementRefused {
        /// Tier already present in the input document.
        tier: ArtifactTier,
    },
    /// Original bytes or reversal metadata required for byte-exact inversion were not retained.
    InsufficientOriginBytesForExactInverse {
        /// Human-readable explanation of what byte information is missing.
        detail: String,
    },
    /// Merged bytes passed to [`strip_cached_sections`] did not match [`ReversalMetadata`].
    MergedDocumentModified {
        /// Expected merged length recorded at projection time.
        expected_len: usize,
        /// Actual merged length supplied to strip.
        found_len: usize,
        /// Expected merged SHA-256 recorded at projection time.
        expected_sha256: Sha256Hex,
        /// Actual merged SHA-256 computed over supplied bytes.
        found_sha256: Sha256Hex,
    },
    /// Supplied [`ReversalMetadata`] carried an unsupported schema version.
    UnsupportedSchemaVersion {
        /// Schema version found in metadata.
        found: u32,
        /// Schema version expected by this implementation ([`PROJECTION_SCHEMA_VERSION`]).
        expected: u32,
    },
}

impl fmt::Display for ProjectionRefusalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 { valid_up_to } => {
                write!(
                    f,
                    "input is not valid UTF-8 (valid prefix: {valid_up_to} bytes)"
                )
            }
            Self::ByteOrderMark => f.write_str("input begins with a UTF-8 byte order mark"),
            Self::SignedInputRefused {
                signature_count,
                unsigned_prefix_bytes,
                unsigned_prefix_sha256,
            } => write!(
                f,
                "refused signed input ({signature_count} signature marker(s), unsigned prefix {unsigned_prefix_bytes} bytes, sha256:{unsigned_prefix_sha256})"
            ),
            Self::SignatureCarryoverForbidden => {
                f.write_str("refused carrying an existing signature onto modified document bytes")
            }
            Self::InPlaceMutationRefused { detail } => {
                write!(f, "refused in-place mutation: {detail}")
            }
            Self::InternalTierNotPublic { tier } => write!(
                f,
                "internal cache tier `{}` has no public `.fab` section marker",
                tier.as_str()
            ),
            Self::UnsupportedOrAmbiguousFraming {
                detail,
                line: Some(line),
            } => {
                write!(
                    f,
                    "unsupported or ambiguous section framing at line {line}: {detail}"
                )
            }
            Self::UnsupportedOrAmbiguousFraming { detail, line: None } => {
                write!(f, "unsupported or ambiguous section framing: {detail}")
            }
            Self::UnrecoverableBareMarkerRewrite { detail } => {
                write!(f, "refused bare-marker rewrite: {detail}")
            }
            Self::BoundaryMismatch { expected, found } => write!(
                f,
                "document boundary mismatch: expected {expected:?}, found {found:?}"
            ),
            Self::IntegritySurfaceMismatch {
                tier,
                expected,
                found,
            } => write!(
                f,
                "integrity surface mismatch for tier `{}`: expected `{}`, found `{}`",
                tier.as_str(),
                expected.as_str(),
                found.as_str()
            ),
            Self::PayloadDigestMismatch {
                tier,
                declared,
                actual,
            } => write!(
                f,
                "payload digest mismatch for tier `{}`: declared `sha256:{declared}`, actual `sha256:{actual}`",
                tier.as_str()
            ),
            Self::DuplicateTargetSection { tier } => {
                write!(f, "duplicate target section for tier `{}`", tier.as_str())
            }
            Self::EmptySectionPayload { tier } => write!(
                f,
                "section payload for tier `{}` is empty or whitespace-only",
                tier.as_str()
            ),
            Self::ExistingSectionReplacementRefused { tier } => write!(
                f,
                "existing `+++ sexp {}` section would be replaced and replacement is disabled",
                tier.as_str()
            ),
            Self::InsufficientOriginBytesForExactInverse { detail } => {
                write!(f, "insufficient original bytes for exact inverse: {detail}")
            }
            Self::MergedDocumentModified {
                expected_len,
                found_len,
                expected_sha256,
                found_sha256,
            } => write!(
                f,
                "merged document does not match reversal metadata (len {found_len} vs {expected_len}, sha256:{found_sha256} vs sha256:{expected_sha256})"
            ),
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported reversal metadata schema version {found} (expected {expected})"
            ),
        }
    }
}

impl std::error::Error for ProjectionRefusalReason {}

/// Return the public `+++ sexp <name>` subname for `tier`, refusing internal tiers like
/// [`ArtifactTier::Iface`].
///
/// # Errors
///
/// Returns [`ProjectionRefusalReason::InternalTierNotPublic`] when `tier` is
/// [`ArtifactTier::Iface`].
pub const fn public_sexp_tier_name(
    tier: ArtifactTier,
) -> Result<&'static str, ProjectionRefusalReason> {
    match tier {
        ArtifactTier::Iface => Err(ProjectionRefusalReason::InternalTierNotPublic { tier }),
        ArtifactTier::Hir => Ok("hir"),
        ArtifactTier::Air => Ok("air"),
        ArtifactTier::Mir => Ok("mir"),
        ArtifactTier::Kir => Ok("kir"),
        ArtifactTier::Lir => Ok("lir"),
    }
}

const fn sexp_kind_to_tier(kind: SexpIrKind) -> ArtifactTier {
    match kind {
        SexpIrKind::Hir => ArtifactTier::Hir,
        SexpIrKind::Air => ArtifactTier::Air,
        SexpIrKind::Mir => ArtifactTier::Mir,
        SexpIrKind::Kir => ArtifactTier::Kir,
        SexpIrKind::Lir => ArtifactTier::Lir,
    }
}

const fn public_sexp_rank(tier: ArtifactTier) -> Option<u8> {
    match tier {
        ArtifactTier::Iface => None,
        ArtifactTier::Hir => Some(8),
        ArtifactTier::Air => Some(9),
        ArtifactTier::Mir => Some(10),
        ArtifactTier::Kir => Some(11),
        ArtifactTier::Lir => Some(12),
    }
}

fn marker_rank(marker_text: &str) -> Option<u8> {
    if marker_text.starts_with(SIGNATURE_PREFIX) {
        return Some(SIGNATURE_SECTION_RANK);
    }
    section_rank(marker_text)
}

/// Inspect a UTF-8 `.fab` document for a terminal `+++ signature` trailer using Faber's literal-
/// aware marker scanner.
///
/// Marker-like lines inside open `«…»` guillemet strings or backtick templates within a Faber
/// section are ignored as payload.
///
/// # Errors
///
/// Returns [`ProjectionRefusalReason::ByteOrderMark`] on leading BOM, or
/// [`ProjectionRefusalReason::UnsupportedOrAmbiguousFraming`] if a signature marker starts at byte
/// zero, precedes a non-signature section, is syntactically malformed under v1 grammar, or has an
/// empty payload.
pub fn inspect_signature_trailer(
    source: &str,
) -> Result<Option<SignatureTrailerInfo>, ProjectionRefusalReason> {
    if source.starts_with(UTF8_BOM) {
        return Err(ProjectionRefusalReason::ByteOrderMark);
    }
    let markers = section_marker_lines(source);
    let Some(first_sig_index) = markers
        .iter()
        .position(|(_, _, text)| is_signature_candidate(text))
    else {
        return Ok(None);
    };

    let (m0, _, _) = markers[first_sig_index];
    if m0 == 0 {
        return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
            detail: "signature section cannot begin at byte 0".to_owned(),
            line: Some(1),
        });
    }
    if !source[..m0].ends_with('\n') {
        return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
            detail: "signature marker does not follow a line ending".to_owned(),
            line: Some(line_number_at(source, m0)),
        });
    }

    let mut parsed_markers = Vec::with_capacity(markers.len() - first_sig_index);
    for offset_idx in first_sig_index..markers.len() {
        let (start, after_line, text) = markers[offset_idx];
        let line = line_number_at(source, start);
        if !is_signature_candidate(text) {
            return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
                detail: format!("non-signature marker `{text}` follows signature trailer"),
                line: Some(line),
            });
        }
        let (signing_alg, digest_alg, declared_digest_hex) = parse_v1_signature_marker(text, line)?;
        let payload_end = markers
            .get(offset_idx + 1)
            .map_or(source.len(), |(next_start, _, _)| {
                content_end(source, after_line, *next_start)
            });
        if source[after_line..payload_end].trim().is_empty() {
            return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
                detail: "signature section payload is empty".to_owned(),
                line: Some(line),
            });
        }
        parsed_markers.push(SignatureMarkerInfo {
            line,
            marker_start: start,
            signing_alg: signing_alg.to_owned(),
            digest_alg: digest_alg.to_owned(),
            declared_digest_hex: declared_digest_hex.to_owned(),
        });
    }

    let separator_eol_len = if source[..m0].ends_with("\r\n") { 2 } else { 1 };
    let unsigned_end = m0 - separator_eol_len;
    let unsigned_prefix_sha256 = Sha256Hex::of_bytes(&source.as_bytes()[..unsigned_end]);

    Ok(Some(SignatureTrailerInfo {
        first_marker_offset: m0,
        separator_eol_len,
        unsigned_prefix_range: ByteRange::new(0, unsigned_end),
        unsigned_prefix_sha256,
        trailer_range: ByteRange::new(unsigned_end, source.len()),
        markers: parsed_markers,
    }))
}

fn is_signature_candidate(marker_text: &str) -> bool {
    marker_text == SIGNATURE_PREFIX
        || marker_text.starts_with("+++ signature ")
        || marker_text.starts_with("+++ signature\t")
}

fn parse_v1_signature_marker(
    text: &str,
    line: usize,
) -> Result<(&str, &str, &str), ProjectionRefusalReason> {
    let invalid = |detail: &str| ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
        detail: format!("malformed signature marker `{text}`: {detail}"),
        line: Some(line),
    };
    let rest = text
        .strip_prefix("+++ signature ")
        .ok_or_else(|| invalid("expected `+++ signature <signing_alg> <digest_alg>:<hex>`"))?;
    if rest.ends_with(' ') {
        return Err(invalid("trailing space is not allowed"));
    }
    let mut parts = rest.split(' ');
    let signing_alg = parts
        .next()
        .ok_or_else(|| invalid("missing signing algorithm"))?;
    let digest_word = parts
        .next()
        .ok_or_else(|| invalid("missing digest token"))?;
    if parts.next().is_some() {
        return Err(invalid("unexpected extra token"));
    }
    if !is_alg_token(signing_alg) {
        return Err(invalid("invalid signing algorithm spelling"));
    }
    let (digest_alg, digest_hex) = digest_word
        .split_once(':')
        .ok_or_else(|| invalid("digest token must use `<alg>:<hex>`"))?;
    if !is_alg_token(digest_alg) {
        return Err(invalid("invalid digest algorithm spelling"));
    }
    let valid_len = if digest_alg == "sha256" {
        digest_hex.len() == 64
    } else {
        (32..=256).contains(&digest_hex.len()) && digest_hex.len().is_multiple_of(2)
    };
    if !valid_len
        || !digest_hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(invalid("invalid lowercase hex digest"));
    }
    Ok((signing_alg, digest_alg, digest_hex))
}

fn is_alg_token(token: &str) -> bool {
    let mut bytes = token.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_lowercase()
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Capture an [`OriginalDocumentSlice`] for `raw_bytes` and validate its framing.
///
/// # Errors
///
/// Returns [`ProjectionRefusalReason`] if UTF-8 decoding fails, a BOM is present, or section/
/// signature framing is invalid or ambiguous.
pub fn snapshot_original_document(
    raw_bytes: &[u8],
    retention: OriginalBytesRetention,
) -> Result<OriginalDocumentSlice, ProjectionRefusalReason> {
    let source = validate_utf8(raw_bytes)?;
    let trailer = inspect_signature_trailer(source)?;
    let unsigned_source = match &trailer {
        Some(info) => &source[..info.unsigned_prefix_range.end],
        None => source,
    };
    let split = split_frontmatter(unsigned_source).map_err(frontmatter_refusal)?;
    build_original_slice(
        raw_bytes,
        source,
        unsigned_source,
        &split,
        trailer,
        retention,
    )
}

fn build_original_slice(
    raw_bytes: &[u8],
    full_source: &str,
    unsigned_source: &str,
    split: &SplitFrontmatter<'_>,
    signature_trailer: Option<SignatureTrailerInfo>,
    retention: OriginalBytesRetention,
) -> Result<OriginalDocumentSlice, ProjectionRefusalReason> {
    let markers = section_marker_lines(unsigned_source);
    let first_header_line = if split.shebang.is_some() { 2 } else { 1 };
    let has_legacy_bare_header = markers.first().is_some_and(|(start, _, text)| {
        *text == BARE_MARKER && line_number_at(unsigned_source, *start) == first_header_line
    });

    let shebang_range = split.shebang.map(|s| ByteRange::new(0, s.len()));
    let program_range = split.has_program.then(|| {
        let start = split.body_byte_offset as usize;
        ByteRange::new(start, start + split.body.len())
    });
    let test_range = split.test.map(|t| {
        let start = t.byte_offset as usize;
        ByteRange::new(start, start + t.content.len())
    });

    let mut non_ir_sections = Vec::new();
    let mut existing_ir_sections = Vec::new();

    for section in &split.sections {
        let content_start = section.byte_offset as usize;
        let content_end_off = content_start + section.content.len();
        let content_range = ByteRange::new(content_start, content_end_off);
        let content_sha256 = Sha256Hex::of_bytes(section.content.as_bytes());
        if let Some(ir) = section.as_ir() {
            let tier = sexp_kind_to_tier(ir.kind);
            let marker_start = markers
                .iter()
                .find(|(start, _, _)| line_number_at(unsigned_source, *start) == ir.line)
                .map_or(content_start, |(start, _, _)| *start);
            let marker_digest = ir
                .digest
                .map(|hex| {
                    Sha256Hex::parse("ir_section.digest", hex).map_err(|err| {
                        ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
                            detail: err.to_string(),
                            line: Some(ir.line),
                        }
                    })
                })
                .transpose()?;
            existing_ir_sections.push(ExistingIrSectionSlice {
                tier,
                line: ir.line,
                section_range: ByteRange::new(marker_start, content_end_off),
                content_range,
                marker_digest,
                content_sha256,
            });
        } else {
            non_ir_sections.push(PreservedSectionSlice {
                format: section.format.to_owned(),
                name: section.name.to_owned(),
                line: section.line,
                content_range,
                content_sha256,
            });
        }
    }

    let kept_raw =
        matches!(retention, OriginalBytesRetention::FullOriginal).then(|| raw_bytes.to_vec());

    Ok(OriginalDocumentSlice {
        byte_len: raw_bytes.len(),
        sha256: Sha256Hex::of_bytes(raw_bytes),
        line_endings: LineEndingStyle::detect(full_source),
        has_trailing_newline: full_source.ends_with('\n'),
        has_shebang: split.shebang.is_some(),
        has_legacy_bare_header,
        shebang_range,
        program_range,
        test_range,
        non_ir_sections,
        existing_ir_sections,
        signature_trailer,
        raw_bytes: kept_raw,
    })
}

/// Inspect all three independent integrity surfaces on `raw_bytes` without conflating them.
///
/// For dual documents, callers pass expected freshness stamps in `expected_freshness_stamps`.
/// Those stamps are never compared against IR-only payload bytes, and IR-only payload digests are
/// never compared against dual freshness stamps.
///
/// # Errors
///
/// Returns [`ProjectionRefusalReason`] if UTF-8 decoding fails, a BOM is present, or section/
/// signature framing is invalid or ambiguous.
pub fn inspect_integrity_surfaces(
    raw_bytes: &[u8],
    expected_freshness_stamps: &BTreeMap<ArtifactTier, Sha256Hex>,
) -> Result<IntegritySurfaceReport, ProjectionRefusalReason> {
    let source = validate_utf8(raw_bytes)?;
    let trailer = inspect_signature_trailer(source)?;
    let unsigned_source = match &trailer {
        Some(info) => &source[..info.unsigned_prefix_range.end],
        None => source,
    };
    let split = split_frontmatter(unsigned_source).map_err(frontmatter_refusal)?;
    let boundary = if split.is_ir_only() {
        DualExportBoundary::IrOnlyDocument
    } else {
        DualExportBoundary::DualWithAuthoredSource
    };

    let mut ir_payload_checks = BTreeMap::new();
    let mut dual_freshness_checks = BTreeMap::new();

    for ir in split.ir_sections() {
        let tier = sexp_kind_to_tier(ir.kind);
        let declared = ir
            .digest
            .map(|hex| {
                Sha256Hex::parse("ir_section.digest", hex).map_err(|err| {
                    ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
                        detail: err.to_string(),
                        line: Some(ir.line),
                    }
                })
            })
            .transpose()?;
        match boundary {
            DualExportBoundary::IrOnlyDocument => {
                let actual = Sha256Hex::of_bytes(ir.content.as_bytes());
                let check = match declared {
                    None => PayloadDigestCheck::Unstamped,
                    Some(declared) if declared == actual => {
                        PayloadDigestCheck::Matches { digest: actual }
                    }
                    Some(declared) => PayloadDigestCheck::Mismatch { declared, actual },
                };
                ir_payload_checks.insert(tier, check);
            }
            DualExportBoundary::DualWithAuthoredSource => {
                let check = match (declared, expected_freshness_stamps.get(&tier)) {
                    (None, _) => FreshnessStampCheck::Unstamped,
                    (Some(declared), Some(expected)) if &declared == expected => {
                        FreshnessStampCheck::Matches { stamp: declared }
                    }
                    (Some(declared), Some(expected)) => FreshnessStampCheck::Mismatch {
                        declared,
                        actual: expected.clone(),
                    },
                    (Some(declared), None) => FreshnessStampCheck::Mismatch {
                        declared,
                        actual: Sha256Hex::of_bytes(&[]),
                    },
                };
                dual_freshness_checks.insert(tier, check);
            }
        }
    }

    let signature_check = match trailer {
        None => SignatureTrailerCheck::Unsigned,
        Some(info) => {
            let mut result = SignatureTrailerCheck::PrefixDigestMatches {
                unsigned_prefix_sha256: info.unsigned_prefix_sha256.clone(),
                signature_count: info.markers.len(),
            };
            for marker in &info.markers {
                if marker.digest_alg != "sha256" {
                    result = SignatureTrailerCheck::UnsupportedDigestAlgorithm {
                        digest_alg: marker.digest_alg.clone(),
                        line: marker.line,
                    };
                    break;
                }
                if marker.declared_digest_hex != info.unsigned_prefix_sha256.as_str() {
                    result = SignatureTrailerCheck::PrefixDigestMismatch {
                        declared: marker.declared_digest_hex.clone(),
                        actual: info.unsigned_prefix_sha256.clone(),
                        line: marker.line,
                    };
                    break;
                }
            }
            result
        }
    };

    Ok(IntegritySurfaceReport {
        boundary,
        ir_payload_checks,
        dual_freshness_checks,
        signature_check,
    })
}

/// Pure out-of-place merge of cached IR sections into raw authored `.fab` bytes.
///
/// Preserves every byte outside edited spans, never mutates `original_bytes`, never alters public
/// `.fab` marker grammar, and never carries an old signature onto modified bytes.
///
/// # Errors
///
/// Returns a typed [`ProjectionRefusalReason`] on invalid UTF-8/BOM, internal tier (`iface`),
/// signed-input refusal, signature carryover attempt, in-place mutation refusal, bare-marker
/// rewrite without verbatim retention, boundary or integrity-surface mismatch, duplicate/empty
/// specs, disallowed replacement, or insufficient retention for exact inversion.
pub fn merge_cached_sections(
    original_bytes: &[u8],
    sections: &[CachedIrSectionSpec],
    plan: &SourceProjectionPlan,
) -> Result<ProjectionOutput, ProjectionRefusalReason> {
    if plan.output_mode == ProjectionOutputMode::InPlace {
        return Err(ProjectionRefusalReason::InPlaceMutationRefused {
            detail: "reversible projection only emits out-of-place documents".to_owned(),
        });
    }
    if sections.iter().any(|spec| spec.carry_existing_signature) {
        return Err(ProjectionRefusalReason::SignatureCarryoverForbidden);
    }

    let source = validate_utf8(original_bytes)?;
    let trailer = inspect_signature_trailer(source)?;
    let unsigned_source = match &trailer {
        Some(info) => &source[..info.unsigned_prefix_range.end],
        None => source,
    };
    if unsigned_source.ends_with('\r') {
        return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
            detail: "document ends with a lone carriage return".to_owned(),
            line: Some(line_number_at(unsigned_source, unsigned_source.len())),
        });
    }

    if let Some(info) = &trailer {
        match plan.signed_input_policy {
            SignedInputPolicy::Refuse => {
                return Err(ProjectionRefusalReason::SignedInputRefused {
                    signature_count: info.markers.len(),
                    unsigned_prefix_bytes: info.unsigned_prefix_range.len(),
                    unsigned_prefix_sha256: info.unsigned_prefix_sha256.clone(),
                });
            }
            SignedInputPolicy::AllowUnsignedOutOfPlaceCopy => {
                if plan.require_exact_inverse
                    && matches!(
                        plan.retention,
                        OriginalBytesRetention::None | OriginalBytesRetention::BoundaryOnly
                    )
                {
                    return Err(
                        ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                            detail: "stripping a signature trailer requires retaining the removed trailer bytes"
                                .to_owned(),
                        },
                    );
                }
            }
        }
    }

    let split = split_frontmatter(unsigned_source).map_err(frontmatter_refusal)?;
    let actual_boundary = if split.is_ir_only() {
        DualExportBoundary::IrOnlyDocument
    } else {
        DualExportBoundary::DualWithAuthoredSource
    };
    if actual_boundary != plan.boundary {
        return Err(ProjectionRefusalReason::BoundaryMismatch {
            expected: plan.boundary,
            found: actual_boundary,
        });
    }

    let original_slice = build_original_slice(
        original_bytes,
        source,
        unsigned_source,
        &split,
        trailer.clone(),
        plan.retention,
    )?;

    if plan.bare_marker_policy == BareMarkerPolicy::RewriteToLabelled
        && original_slice.has_legacy_bare_header
        && plan.retention != OriginalBytesRetention::FullOriginal
    {
        return Err(ProjectionRefusalReason::UnrecoverableBareMarkerRewrite {
            detail: "rewriting a legacy bare `+++` header requires `OriginalBytesRetention::FullOriginal`"
                .to_owned(),
        });
    }

    let eol = LineEndingStyle::detect(unsigned_source).inserted_eol();
    let expected_surface = match plan.boundary {
        DualExportBoundary::DualWithAuthoredSource => {
            ProjectionIntegritySurface::DualFreshnessStamp
        }
        DualExportBoundary::IrOnlyDocument => ProjectionIntegritySurface::IrOnlyPayloadDigest,
    };

    let mut seen_tiers = BTreeSet::new();
    let mut validated_specs: BTreeMap<
        (u8, ArtifactTier),
        (&CachedIrSectionSpec, &'static str, String),
    > = BTreeMap::new();
    for spec in sections {
        let tier_name = public_sexp_tier_name(spec.tier)?;
        if !seen_tiers.insert(spec.tier) {
            return Err(ProjectionRefusalReason::DuplicateTargetSection { tier: spec.tier });
        }
        if spec.payload.trim().is_empty() {
            return Err(ProjectionRefusalReason::EmptySectionPayload { tier: spec.tier });
        }
        let mut written_payload = spec.payload.clone();
        if !written_payload.ends_with('\n') {
            written_payload.push_str(eol);
        }
        match (&spec.digest, plan.boundary) {
            (CachedSectionDigest::Unstamped, _)
            | (
                CachedSectionDigest::DualFreshness { .. },
                DualExportBoundary::DualWithAuthoredSource,
            ) => {}
            (CachedSectionDigest::IrOnlyPayload { digest }, DualExportBoundary::IrOnlyDocument) => {
                let actual = Sha256Hex::of_bytes(written_payload.as_bytes());
                if digest != &actual {
                    return Err(ProjectionRefusalReason::PayloadDigestMismatch {
                        tier: spec.tier,
                        declared: digest.clone(),
                        actual,
                    });
                }
            }
            (
                CachedSectionDigest::IrOnlyPayload { .. },
                DualExportBoundary::DualWithAuthoredSource,
            ) => {
                return Err(ProjectionRefusalReason::IntegritySurfaceMismatch {
                    tier: spec.tier,
                    expected: ProjectionIntegritySurface::DualFreshnessStamp,
                    found: ProjectionIntegritySurface::IrOnlyPayloadDigest,
                });
            }
            (CachedSectionDigest::DualFreshness { .. }, DualExportBoundary::IrOnlyDocument) => {
                return Err(ProjectionRefusalReason::IntegritySurfaceMismatch {
                    tier: spec.tier,
                    expected: ProjectionIntegritySurface::IrOnlyPayloadDigest,
                    found: ProjectionIntegritySurface::DualFreshnessStamp,
                });
            }
        }
        let rank = public_sexp_rank(spec.tier)
            .ok_or(ProjectionRefusalReason::InternalTierNotPublic { tier: spec.tier })?;
        validated_specs.insert((rank, spec.tier), (spec, tier_name, written_payload));
    }

    let existing_by_tier: BTreeMap<ArtifactTier, &ExistingIrSectionSlice> = original_slice
        .existing_ir_sections
        .iter()
        .map(|entry| (entry.tier, entry))
        .collect();

    for &(_, tier) in validated_specs.keys() {
        if existing_by_tier.contains_key(&tier) {
            if !plan.allow_replace_existing {
                return Err(ProjectionRefusalReason::ExistingSectionReplacementRefused { tier });
            }
            if plan.require_exact_inverse
                && matches!(
                    plan.retention,
                    OriginalBytesRetention::None | OriginalBytesRetention::BoundaryOnly
                )
            {
                return Err(
                    ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                        detail: format!(
                            "replacing existing `+++ sexp {}` section requires retaining original section bytes",
                            tier.as_str()
                        ),
                    },
                );
            }
        }
    }

    let will_mutate = !validated_specs.is_empty() || trailer.is_some();
    if will_mutate && plan.require_exact_inverse && plan.retention == OriginalBytesRetention::None {
        return Err(
            ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                detail:
                    "exact reversal requires retaining boundary metadata and any replaced bytes"
                        .to_owned(),
            },
        );
    }

    let markers = section_marker_lines(unsigned_source);
    let mut planned: BTreeMap<usize, PlannedEdit> = BTreeMap::new();

    for (&(rank, tier), (spec, tier_name, written_payload)) in &validated_specs {
        let block = format_sexp_section(tier_name, &spec.digest, written_payload, eol);
        if let Some(existing) = existing_by_tier.get(&tier) {
            planned.insert(
                existing.section_range.start,
                PlannedEdit::Replace {
                    original_end: existing.section_range.end,
                    tier,
                    replacement: block,
                },
            );
        } else {
            let insert_at = markers
                .iter()
                .find(|(_, _, text)| {
                    marker_rank(text).is_some_and(|existing_rank| existing_rank > rank)
                })
                .map_or(unsigned_source.len(), |(start, _, _)| *start);
            match planned.get_mut(&insert_at) {
                Some(PlannedEdit::Insert { items }) => items.push((tier, block)),
                _ => {
                    planned.insert(
                        insert_at,
                        PlannedEdit::Insert {
                            items: vec![(tier, block)],
                        },
                    );
                }
            }
        }
    }

    if let Some(info) = &trailer {
        planned.insert(
            info.trailer_range.start,
            PlannedEdit::StripTrailer {
                original_end: info.trailer_range.end,
                signature_count: info.markers.len(),
            },
        );
    }

    let mut merged = Vec::with_capacity(original_bytes.len() + 128);
    let mut edits = Vec::new();
    let mut cursor = 0usize;

    for (edit_start, edit) in planned {
        if edit_start < cursor || edit_start > original_bytes.len() {
            return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
                detail: "computed overlapping section edit".to_owned(),
                line: None,
            });
        }
        merged.extend_from_slice(&original_bytes[cursor..edit_start]);
        let merged_start = merged.len();

        match edit {
            PlannedEdit::Insert { items } => {
                let is_eof = edit_start == unsigned_source.len();
                let prefix = &unsigned_source[..edit_start];
                let mut inserted = String::new();
                let mut added_final_newline = false;
                if is_eof {
                    if !prefix.is_empty() {
                        if prefix.ends_with('\n') {
                            inserted.push_str(eol);
                        } else {
                            inserted.push_str(eol);
                            inserted.push_str(eol);
                            added_final_newline = true;
                        }
                    }
                    for (idx, (_, block)) in items.iter().enumerate() {
                        if idx > 0 {
                            inserted.push_str(eol);
                        }
                        inserted.push_str(block);
                    }
                } else {
                    if !prefix.is_empty()
                        && !prefix.ends_with("\n\n")
                        && !prefix.ends_with("\r\n\r\n")
                    {
                        if prefix.ends_with('\n') {
                            inserted.push_str(eol);
                        } else {
                            inserted.push_str(eol);
                            inserted.push_str(eol);
                        }
                    }
                    for (idx, (_, block)) in items.iter().enumerate() {
                        if idx > 0 {
                            inserted.push_str(eol);
                        }
                        inserted.push_str(block);
                    }
                    inserted.push_str(eol);
                }

                let tiers = items.into_iter().map(|(tier, _)| tier).collect();
                merged.extend_from_slice(inserted.as_bytes());
                if plan.retention != OriginalBytesRetention::None {
                    let kind = if added_final_newline {
                        ProjectionEditKind::InsertedSectionsWithAddedNewline { tiers }
                    } else {
                        ProjectionEditKind::InsertedSections { tiers }
                    };
                    edits.push(ByteEditRecord {
                        original_start: edit_start,
                        original_len: 0,
                        merged_start,
                        merged_len: inserted.len(),
                        original_bytes: Vec::new(),
                        kind,
                    });
                }
                cursor = edit_start;
            }
            PlannedEdit::Replace {
                original_end,
                tier,
                replacement,
            } => {
                if original_end < edit_start || original_end > original_bytes.len() {
                    return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
                        detail: "replacement span out of document bounds".to_owned(),
                        line: None,
                    });
                }
                let removed = &original_bytes[edit_start..original_end];
                merged.extend_from_slice(replacement.as_bytes());
                if matches!(
                    plan.retention,
                    OriginalBytesRetention::ReplacedAndBoundary
                        | OriginalBytesRetention::FullOriginal
                ) {
                    edits.push(ByteEditRecord {
                        original_start: edit_start,
                        original_len: removed.len(),
                        merged_start,
                        merged_len: replacement.len(),
                        original_bytes: removed.to_vec(),
                        kind: ProjectionEditKind::ReplacedSection { tier },
                    });
                }
                cursor = original_end;
            }
            PlannedEdit::StripTrailer {
                original_end,
                signature_count,
            } => {
                if original_end < edit_start || original_end > original_bytes.len() {
                    return Err(ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
                        detail: "signature trailer span out of document bounds".to_owned(),
                        line: None,
                    });
                }
                let removed = &original_bytes[edit_start..original_end];
                if matches!(
                    plan.retention,
                    OriginalBytesRetention::ReplacedAndBoundary
                        | OriginalBytesRetention::FullOriginal
                ) {
                    edits.push(ByteEditRecord {
                        original_start: edit_start,
                        original_len: removed.len(),
                        merged_start,
                        merged_len: 0,
                        original_bytes: removed.to_vec(),
                        kind: ProjectionEditKind::StrippedSignatureTrailer { signature_count },
                    });
                }
                cursor = original_end;
            }
        }
    }

    merged.extend_from_slice(&original_bytes[cursor..]);

    let merged_str = validate_utf8(&merged)?;
    if inspect_signature_trailer(merged_str)?.is_some() {
        return Err(ProjectionRefusalReason::SignatureCarryoverForbidden);
    }
    let merged_split = split_frontmatter(merged_str).map_err(frontmatter_refusal)?;
    let merged_boundary = if merged_split.is_ir_only() {
        DualExportBoundary::IrOnlyDocument
    } else {
        DualExportBoundary::DualWithAuthoredSource
    };
    if merged_boundary != plan.boundary {
        return Err(ProjectionRefusalReason::BoundaryMismatch {
            expected: plan.boundary,
            found: merged_boundary,
        });
    }

    let merged_sha256 = Sha256Hex::of_bytes(&merged);
    let reversal = ReversalMetadata {
        schema_version: PROJECTION_SCHEMA_VERSION,
        retention: plan.retention,
        original: original_slice,
        merged_len: merged.len(),
        merged_sha256,
        edits,
        stripped_signature_trailer: trailer.is_some(),
    };

    Ok(ProjectionOutput {
        merged_bytes: merged,
        reversal,
        projected_surface: expected_surface,
        stripped_signatures_from_copy: trailer.is_some(),
    })
}

/// Restore the byte-for-byte original authored document from `merged_bytes`.
///
/// Fails closed whenever exact inversion cannot be proven:
/// - Signed documents without [`ReversalMetadata`] are refused with
///   [`ProjectionRefusalReason::SignedInputRefused`].
/// - Documents containing `+++ sexp` sections without [`ReversalMetadata`] are refused with
///   [`ProjectionRefusalReason::InsufficientOriginBytesForExactInverse`], because Faber's visual
///   blank-line separator collapses missing-final-newline and single-final-newline inputs and
///   cannot prove whether a section was previously authored or replaced.
/// - Tampered `merged_bytes` (length or SHA-256 mismatch against `reversal`) are refused with
///   [`ProjectionRefusalReason::MergedDocumentModified`].
///
/// # Errors
///
/// Returns a typed [`ProjectionRefusalReason`] if exact byte restoration cannot be verified.
pub fn strip_cached_sections(
    merged_bytes: &[u8],
    reversal: Option<&ReversalMetadata>,
) -> Result<Vec<u8>, ProjectionRefusalReason> {
    let Some(meta) = reversal else {
        let source = validate_utf8(merged_bytes)?;
        if let Some(info) = inspect_signature_trailer(source)? {
            return Err(ProjectionRefusalReason::SignedInputRefused {
                signature_count: info.markers.len(),
                unsigned_prefix_bytes: info.unsigned_prefix_range.len(),
                unsigned_prefix_sha256: info.unsigned_prefix_sha256,
            });
        }
        let split = split_frontmatter(source).map_err(frontmatter_refusal)?;
        if !split.ir_sections().is_empty() {
            return Err(
                ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                    detail: "cannot strip `+++ sexp` sections verbatim without reversal metadata (separator newline and prior-section state are ambiguous)"
                        .to_owned(),
                },
            );
        }
        return Ok(merged_bytes.to_vec());
    };

    if meta.schema_version != PROJECTION_SCHEMA_VERSION {
        return Err(ProjectionRefusalReason::UnsupportedSchemaVersion {
            found: meta.schema_version,
            expected: PROJECTION_SCHEMA_VERSION,
        });
    }

    let found_sha256 = Sha256Hex::of_bytes(merged_bytes);
    if merged_bytes.len() != meta.merged_len || found_sha256 != meta.merged_sha256 {
        return Err(ProjectionRefusalReason::MergedDocumentModified {
            expected_len: meta.merged_len,
            found_len: merged_bytes.len(),
            expected_sha256: meta.merged_sha256.clone(),
            found_sha256,
        });
    }

    if meta.retention == OriginalBytesRetention::None {
        if merged_bytes.len() == meta.original.byte_len && found_sha256 == meta.original.sha256 {
            return Ok(merged_bytes.to_vec());
        }
        return Err(
            ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                detail: "reversal metadata used `OriginalBytesRetention::None`".to_owned(),
            },
        );
    }

    if let Some(full) = &meta.original.raw_bytes {
        if full.len() == meta.original.byte_len && Sha256Hex::of_bytes(full) == meta.original.sha256
        {
            return Ok(full.clone());
        }
        return Err(
            ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                detail: "retained full original snapshot failed digest verification".to_owned(),
            },
        );
    }

    let mut restored = merged_bytes.to_vec();
    let mut prev_merged_end: Option<usize> = None;

    for edit in &meta.edits {
        let end = edit
            .merged_start
            .checked_add(edit.merged_len)
            .ok_or_else(
                || ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                    detail: "edit offset overflow".to_owned(),
                },
            )?;
        if end > restored.len() {
            return Err(
                ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                    detail: "edit range exceeds merged document length".to_owned(),
                },
            );
        }
        if let Some(prev) = prev_merged_end
            && edit.merged_start < prev
        {
            return Err(
                ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                    detail: "reversal edits overlap".to_owned(),
                },
            );
        }
        if edit.original_bytes.len() != edit.original_len {
            return Err(
                ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                    detail: "edit is missing retained original bytes required for exact inverse"
                        .to_owned(),
                },
            );
        }
        prev_merged_end = Some(end);
    }

    for edit in meta.edits.iter().rev() {
        let end = edit.merged_start + edit.merged_len;
        restored.splice(edit.merged_start..end, edit.original_bytes.iter().copied());
    }

    if restored.len() != meta.original.byte_len
        || Sha256Hex::of_bytes(&restored) != meta.original.sha256
    {
        return Err(
            ProjectionRefusalReason::InsufficientOriginBytesForExactInverse {
                detail: "reconstructed bytes did not match original length and SHA-256".to_owned(),
            },
        );
    }

    Ok(restored)
}

enum PlannedEdit {
    Insert {
        items: Vec<(ArtifactTier, String)>,
    },
    Replace {
        original_end: usize,
        tier: ArtifactTier,
        replacement: String,
    },
    StripTrailer {
        original_end: usize,
        signature_count: usize,
    },
}

fn format_sexp_section(
    tier_name: &str,
    digest: &CachedSectionDigest,
    written_payload: &str,
    eol: &str,
) -> String {
    let mut out = String::with_capacity(written_payload.len() + 96);
    out.push_str("+++ sexp ");
    out.push_str(tier_name);
    match digest {
        CachedSectionDigest::Unstamped => {}
        CachedSectionDigest::DualFreshness { stamp } => {
            out.push_str(" sha256:");
            out.push_str(stamp.as_str());
        }
        CachedSectionDigest::IrOnlyPayload { digest } => {
            out.push_str(" sha256:");
            out.push_str(digest.as_str());
        }
    }
    out.push_str(eol);
    out.push_str(written_payload);
    out
}

fn validate_utf8(bytes: &[u8]) -> Result<&str, ProjectionRefusalReason> {
    let text = std::str::from_utf8(bytes).map_err(|err| ProjectionRefusalReason::InvalidUtf8 {
        valid_up_to: err.valid_up_to(),
    })?;
    if text.starts_with(UTF8_BOM) {
        return Err(ProjectionRefusalReason::ByteOrderMark);
    }
    Ok(text)
}

fn frontmatter_refusal(err: FrontmatterError) -> ProjectionRefusalReason {
    match err {
        FrontmatterError::ByteOrderMark => ProjectionRefusalReason::ByteOrderMark,
        other => ProjectionRefusalReason::UnsupportedOrAmbiguousFraming {
            line: other.line(),
            detail: other.to_string(),
        },
    }
}

fn line_number_at(source: &str, byte_offset: usize) -> usize {
    let clamped = byte_offset.min(source.len());
    source.as_bytes()[..clamped]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

fn content_end(source: &str, start: usize, end: usize) -> usize {
    let slice = &source[start..end];
    let ending_len = if slice.ends_with("\r\n") {
        2
    } else if slice.ends_with('\n') {
        1
    } else {
        return end;
    };
    let ending_start = end - ending_len;
    let line_start = source[start..ending_start]
        .rfind('\n')
        .map_or(start, |offset| start + offset + 1);
    let line = source[line_start..ending_start]
        .strip_suffix('\r')
        .unwrap_or(&source[line_start..ending_start]);
    if line.is_empty() { ending_start } else { end }
}

#[cfg(test)]
#[path = "projection_test.rs"]
mod projection_test;
