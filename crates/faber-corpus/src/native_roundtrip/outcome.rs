//! Structured outcome classification separating expected source errors from failed baseline
//! stages, capability refusals, missing context, unsupported documents, and infrastructure errors.
//!
//! Reuses `crate::resolve_case`, `crate::diagnostic_tokens_match`,
//! `crate::judge_reject_diagnostic_tokens`, and `crate::RefusalClass::from_diagnostic_id` on the
//! `"faber"` route (never `"roundtrip"` Latin applicability drops or unrelated backend target
//! overrides such as `[case.targets.c]`).
//!
//! Diagnostics are identified structurally by `(phase, code, diagnostic_id, issue, sorted args)`
//! with multiplicity tracked explicitly; localized prose (`message` / `help`) is never inspected.
//! Warnings and advisories (`severity` of `"warning"` or `"info"`) are always recorded separately
//! from error diagnostics.

#[cfg(test)]
#[path = "outcome_test.rs"]
mod tests;

use crate::fixture::InputSections;
use crate::native_roundtrip::inventory::{InventoryEntry, TargetOverrideSummary};
use crate::native_roundtrip::reference::{
    RecordedDiagnostic, RecordedSpan, ReferenceEntry, ReferenceStage, ReferenceStatus,
};
use crate::{
    CaseSpec, RefusalClass, TargetExpectation, diagnostic_tokens_match,
    judge_reject_diagnostic_tokens, resolve_case,
};
use radix::module::diagnostics::{DiagnosticId, is_flat_diagnostic_code, lookup_by_code};
use radix::module::semantic::{catalog_semantic, catalog_syntax};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

/// Schema version written into every judged outcome record.
pub const OUTCOME_SCHEMA_VERSION: u32 = 1;

/// Route name passed to `crate::resolve_case` when resolving Faber frontend expectations.
///
/// Using `"faber"` avoids `"roundtrip"` Latin applicability drops and ignores unrelated backend
/// target overrides (for example `[case.targets.c]`).
pub const FABER_ROUTE: &str = "faber";

/// Coarse compiler phase family used for strict phase-compatible reject judging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseFamily {
    /// Filesystem or source-loading phase.
    Io,
    /// Lexing / tokenization phase.
    Lex,
    /// Parsing / grammar phase.
    Parse,
    /// Semantic analysis phases (`resolve`, `lower`, `typecheck`, `analysis`).
    Semantic,
    /// MIR lowering or validation phase.
    Mir,
    /// Target code generation phase.
    Codegen,
    /// Tooling, packaging, locale, or document-policy phase.
    Tool,
}

impl PhaseFamily {
    /// Map a lowercase compiler phase label (`RecordedDiagnostic::phase`) to its family.
    #[must_use]
    pub fn from_phase(phase: &str) -> Option<Self> {
        match phase {
            "io" => Some(Self::Io),
            "lex" => Some(Self::Lex),
            "parse" => Some(Self::Parse),
            "resolve" | "lower" | "typecheck" | "analysis" => Some(Self::Semantic),
            "mir" => Some(Self::Mir),
            "codegen" => Some(Self::Codegen),
            "tool" => Some(Self::Tool),
            _ => None,
        }
    }

    /// Return the stable lowercase string identifier for this phase family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Io => "io",
            Self::Lex => "lex",
            Self::Parse => "parse",
            Self::Semantic => "semantic",
            Self::Mir => "mir",
            Self::Codegen => "codegen",
            Self::Tool => "tool",
        }
    }

    /// Return whether this phase family belongs to source-analysis front-end stages.
    #[must_use]
    pub const fn is_source_phase(self) -> bool {
        matches!(self, Self::Lex | Self::Parse | Self::Semantic)
    }
}

/// Top-level judged outcome classification for one corpus case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeKind {
    /// Source accepted, emitted, revalidated, and (when supplied) normalized cleanly on a positive
    /// case.
    Emitted,
    /// Source-phase rejection satisfying every expected source reject token with compatible phase
    /// and structured diagnostic identity.
    ExpectedReject,
    /// Case declared expected source reject token(s), but the frontend accepted/emitted it.
    UnexpectedAccept,
    /// Positive case failed in source analysis with an ordinary error, or a reject case produced
    /// missing, wrong, wrong-phase, or post-source-only diagnostics.
    UnexpectedReject,
    /// Source or prepare capability refusal (`RefusalClass::NotYet` / `RefusalClass::Never`),
    /// distinct from ordinary unexpected rejects.
    CapabilityRefusal,
    /// Missing file, import, library home, locale pack, or I/O context.
    MissingContext,
    /// Unsupported or protected document structure (for example `HeaderOnly`, signed immutable
    /// documents, missing Faber section, or deferred test-only input without normalization).
    UnsupportedDocument,
    /// Post-source pipeline failure (`Emit`, `CommentPreserve`, `Revalidate`), formatter /
    /// normalization failure on previously accepted input, or harness integrity error.
    InfrastructureFailure,
}

impl OutcomeKind {
    /// Return the stable lowercase string identifier for this outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Emitted => "emitted",
            Self::ExpectedReject => "expected_reject",
            Self::UnexpectedAccept => "unexpected_accept",
            Self::UnexpectedReject => "unexpected_reject",
            Self::CapabilityRefusal => "capability_refusal",
            Self::MissingContext => "missing_context",
            Self::UnsupportedDocument => "unsupported_document",
            Self::InfrastructureFailure => "infrastructure_failure",
        }
    }
}

/// Canonical named diagnostic argument stored inside [`DiagnosticKey`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DiagnosticKeyArg {
    /// Static template key (for example `issue`, `expected`, `name`).
    pub name: String,
    /// Owned argument value.
    pub value: String,
}

/// Prose-free structural diagnostic identity used for equality and multiset comparison.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DiagnosticKey {
    /// Lowercase compiler phase label.
    pub phase: String,
    /// Flat `[EWI]nnnn` or legacy diagnostic code, when present.
    pub code: Option<String>,
    /// Central registry identifier, when present.
    pub diagnostic_id: Option<String>,
    /// First `issue` argument value, when present.
    pub issue: Option<String>,
    /// Canonical sorted `(name, value)` arguments preserving duplicate entries.
    pub args: Vec<DiagnosticKeyArg>,
}

/// Return whether a named diagnostic argument is volatile or non-portable and must be excluded
/// from [`DiagnosticKey`] equality identity.
///
/// Source byte offsets, spans, and line numbers (`binding_start`, `binding_end`,
/// `definition_start`, `definition_end`, `capture_span`, `capture_spans`, `previous_span`,
/// `first_line`) shift with formatting and layout. On `E1792` (`FaberDirectiveInvalid`) and
/// `E0457` (`InvalidBase64`), `reason` carries rendered English prose rather than a stable
/// diagnostic slug; on `E0088` (`LoadFailed`), `detail` carries Rust library `Display` prose.
#[must_use]
pub fn is_volatile_diagnostic_arg(code_or_id: Option<&str>, arg_name: &str) -> bool {
    if matches!(
        arg_name,
        "binding_start"
            | "binding_end"
            | "definition_start"
            | "definition_end"
            | "capture_span"
            | "capture_spans"
            | "previous_span"
            | "first_line"
    ) {
        return true;
    }
    if arg_name == "reason"
        && matches!(
            code_or_id,
            Some(code)
                if code == DiagnosticId::FaberDirectiveInvalid.code()
                    || code == DiagnosticId::InvalidBase64.code()
        )
    {
        return true;
    }
    arg_name == "detail" && code_or_id == Some(DiagnosticId::LoadFailed.code())
}

fn is_volatile_for_diagnostic(diagnostic: &RecordedDiagnostic, arg_name: &str) -> bool {
    is_volatile_diagnostic_arg(diagnostic.code.as_deref(), arg_name)
        || is_volatile_diagnostic_arg(diagnostic.diagnostic_id.as_deref(), arg_name)
}

impl DiagnosticKey {
    /// Construct a prose-free key from a [`RecordedDiagnostic`], omitting spans, line numbers,
    /// and classified volatile/prose arguments.
    #[must_use]
    pub fn from_recorded(diagnostic: &RecordedDiagnostic) -> Self {
        let mut args: Vec<DiagnosticKeyArg> = diagnostic
            .args
            .iter()
            .filter(|arg| !is_volatile_for_diagnostic(diagnostic, &arg.name))
            .map(|arg| DiagnosticKeyArg {
                name: arg.name.clone(),
                value: arg.value.clone(),
            })
            .collect();
        args.sort();
        Self {
            phase: diagnostic.phase.clone(),
            code: diagnostic.code.clone(),
            diagnostic_id: diagnostic.diagnostic_id.clone(),
            issue: diagnostic.issue.clone(),
            args,
        }
    }
}

/// Original location metadata retained outside [`DiagnosticKey`] equality identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticLocation {
    /// Optional byte-offset span.
    pub span: Option<RecordedSpan>,
    /// Optional one-based physical line number.
    pub line: Option<u32>,
}

/// Grouped summary of identical [`DiagnosticKey`] entries with explicit multiplicity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredDiagnosticSummary {
    /// Canonical prose-free identity.
    pub key: DiagnosticKey,
    /// Number of occurrences matching `key`.
    pub multiplicity: usize,
    /// Original source locations retained for diagnostics and diffs.
    pub locations: Vec<DiagnosticLocation>,
    /// Excluded volatile or rendered-prose arguments retained for human investigation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub volatile_args: Vec<DiagnosticKeyArg>,
}

/// Key and occurrence count reported in [`DiagnosticMultisetDiff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticKeyCount {
    /// Canonical prose-free diagnostic identity.
    pub key: DiagnosticKey,
    /// Occurrence count.
    pub count: usize,
}

/// Multiplicity discrepancy for a key present on both sides with different counts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticMultiplicityMismatch {
    /// Canonical prose-free diagnostic identity.
    pub key: DiagnosticKey,
    /// Expected occurrence count.
    pub expected_count: usize,
    /// Observed occurrence count.
    pub observed_count: usize,
}

/// Exact multiset comparison result between expected and observed [`DiagnosticKey`] lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticMultisetDiff {
    /// `true` iff `missing`, `extra`, and `count_mismatches` are all empty.
    pub matches: bool,
    /// Keys present in `expected` and absent from `observed`.
    pub missing: Vec<DiagnosticKeyCount>,
    /// Keys present in `observed` and absent from `expected`.
    pub extra: Vec<DiagnosticKeyCount>,
    /// Keys present in both sides with differing occurrence counts.
    pub count_mismatches: Vec<DiagnosticMultiplicityMismatch>,
}

/// Optional status reported by A3 normalization / canonicalization into A4's judge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationStatus {
    /// Normalization completed cleanly.
    Succeeded,
    /// Normalization/formatter failed on previously accepted input.
    Failed,
    /// Normalization preserved headers only because the document is intentionally header-only.
    HeaderOnly,
    /// Document structure is unsupported for normalization (for example signed immutable content).
    UnsupportedDocument,
    /// Harness or I/O integrity failure while running normalization.
    HarnessFailure,
}

/// Explicit normalization stage outcome passed by A5 (`snapshot.rs`) into [`judge_case_outcome`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizationOutcomeInput {
    /// Normalization status.
    pub status: NormalizationStatus,
    /// Pipeline stage label (for example `"canonicalize"`, `"format"`, `"revalidate"`).
    pub stage: String,
    /// Optional structured reason string.
    pub reason: Option<String>,
    /// Diagnostics emitted during normalization (errors and warnings kept separated by judge).
    pub diagnostics: Vec<RecordedDiagnostic>,
}

/// Match result for one expected source reject token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenMatchStatus {
    /// Matched a source-phase error diagnostic with a compatible phase family.
    Matched,
    /// Did not appear in source or post-source error diagnostics.
    Missing,
    /// Matched a source-phase error diagnostic whose phase family conflicted with the expected
    /// phase family.
    WrongPhase,
    /// No authoritative expected phase family exists for this token (fail-closed).
    UnmappedPhase,
    /// Appeared only in post-source error diagnostics (cannot satisfy a source reject).
    PostSourceOnly,
}

/// Per-token audit record for expected source reject evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedRejectDetail {
    /// Expected token from the source header (`diagnostic` / `diagnostics`).
    pub token: String,
    /// Expected phase family resolved from caller hints, legacy prefix, or registry metadata.
    pub expected_phase: Option<PhaseFamily>,
    /// Observed diagnostic phase when a candidate match was seen.
    pub matched_phase: Option<String>,
    /// Observed diagnostic code when a candidate match was seen.
    pub matched_code: Option<String>,
    /// Match verdict for this token.
    pub status: TokenMatchStatus,
}

/// Source-route expectations derived from an [`InventoryEntry`] via `crate::resolve_case`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSourceExpectations {
    /// Deduplicated expected source reject tokens (never backend target overrides).
    pub expected_reject_tokens: Vec<String>,
    /// Case `[build].target` metadata preserved without dropping source expectations.
    pub bound_target: Option<String>,
    /// Non-Faber `[case.targets.*]` overrides kept separate from source expectations.
    pub ignored_target_overrides: BTreeMap<String, TargetOverrideSummary>,
}

/// Complete judged outcome for one corpus case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JudgedCaseOutcome {
    /// Schema version (`1`).
    pub schema: u32,
    /// Slash-separated relative path matching `inventory.jsonl` and `reference.jsonl`.
    pub path: String,
    /// Suite-relative corpus identifier.
    pub case_id: String,
    /// SHA-256 hex digest of the raw input file bytes.
    pub input_sha256: String,
    /// Resolved reader locale.
    pub locale: String,
    /// Final outcome classification.
    pub outcome: OutcomeKind,
    /// Human-readable classification explanation (never parsed as machine truth).
    pub reason: Option<String>,
    /// Refusal class label (`"designed"`, `"not-yet"`, or `"never"`) when applicable.
    pub refusal_class: Option<String>,
    /// Underlying reference capture status.
    pub reference_status: ReferenceStatus,
    /// Underlying reference capture stage.
    pub reference_stage: ReferenceStage,
    /// Underlying normalization status when supplied.
    pub normalization_status: Option<NormalizationStatus>,
    /// Informational `[build].target` declared in frontmatter.
    pub bound_target: Option<String>,
    /// Expected source reject tokens evaluated on the `"faber"` route.
    pub expected_reject_tokens: Vec<String>,
    /// Backend `[case.targets.*]` overrides ignored for the `"faber"` route.
    pub ignored_target_overrides: BTreeMap<String, TargetOverrideSummary>,
    /// Per-token audit trail when `expected_reject_tokens` is non-empty.
    pub reject_checks: Vec<ExpectedRejectDetail>,
    /// Structured summary of source-stage error diagnostics.
    pub source_errors: Vec<StructuredDiagnosticSummary>,
    /// Structured summary of post-source (`Emit`, `CommentPreserve`, `Revalidate`) error
    /// diagnostics.
    pub post_source_errors: Vec<StructuredDiagnosticSummary>,
    /// Structured summary of normalization-stage error diagnostics.
    pub normalization_errors: Vec<StructuredDiagnosticSummary>,
    /// Non-error warnings and advisories across all stages, separated from errors.
    pub warnings: Vec<RecordedDiagnostic>,
    /// Raw source-stage diagnostics preserved from `ReferenceEntry`.
    pub source_diagnostics: Vec<RecordedDiagnostic>,
    /// Raw post-source diagnostics preserved from `ReferenceEntry`.
    pub post_source_diagnostics: Vec<RecordedDiagnostic>,
    /// Raw normalization diagnostics preserved when supplied.
    pub normalization_diagnostics: Vec<RecordedDiagnostic>,
}

/// Resolve source-header expectations for `inv` on the `"faber"` route using
/// `crate::resolve_case`.
///
/// Clears `bound_target` on the temporary `CaseSpec` passed into `resolve_case` so package build
/// targets do not drop source expectations, and keeps non-`"faber"` `[case.targets.*]` entries in
/// `ignored_target_overrides`.
///
/// # Errors
///
/// Returns an error if `crate::resolve_case` rejects the synthesized case specification.
pub fn resolve_source_expectations(
    inv: &InventoryEntry,
) -> Result<ResolvedSourceExpectations, String> {
    let mut targets = BTreeMap::new();
    let mut ignored_target_overrides = BTreeMap::new();
    for (name, override_summary) in &inv.target_overrides {
        let mut pin = TargetExpectation::pass();
        pin.accepts = override_summary.accepts;
        pin.rejects = override_summary.rejects;
        pin.reject_tokens.clone_from(&override_summary.diagnostics);
        targets.insert(name.clone(), pin);
        if name != FABER_ROUTE {
            ignored_target_overrides.insert(name.clone(), override_summary.clone());
        }
    }

    let spec = CaseSpec {
        id: inv.case_id.clone(),
        input: PathBuf::from(&inv.path),
        dir: PathBuf::from(&inv.path)
            .parent()
            .map_or_else(|| PathBuf::from("."), PathBuf::from),
        rooted: false,
        single_file: true,
        group: None,
        category: inv.category.clone(),
        domain: inv.domain.clone(),
        args: Vec::new(),
        expect: None,
        targets,
        diagnostics: inv.reject_tokens.clone(),
        // Preserve frontmatter [build].target as metadata instead of letting resolve_case mark the
        // Faber frontend route as NotApplicable and clear source reject_tokens.
        bound_target: None,
        needs_device_only: false,
        frontmatter_category: None,
        sections: InputSections::default(),
    };

    let resolved = resolve_case(spec, FABER_ROUTE, &BTreeMap::new(), None)?;
    Ok(ResolvedSourceExpectations {
        expected_reject_tokens: resolved.target.reject_tokens,
        bound_target: inv.bound_target.clone(),
        ignored_target_overrides,
    })
}

/// Group `diagnostics` into sorted, prose-free [`StructuredDiagnosticSummary`] rows preserving
/// multiplicity and keeping original locations and volatile arguments outside key equality.
#[must_use]
pub fn summarize_diagnostics(
    diagnostics: &[RecordedDiagnostic],
) -> Vec<StructuredDiagnosticSummary> {
    let mut grouped: BTreeMap<
        DiagnosticKey,
        (usize, Vec<DiagnosticLocation>, Vec<DiagnosticKeyArg>),
    > = BTreeMap::new();
    for diagnostic in diagnostics {
        let key = DiagnosticKey::from_recorded(diagnostic);
        let entry = grouped
            .entry(key)
            .or_insert_with(|| (0, Vec::new(), Vec::new()));
        entry.0 += 1;
        entry.1.push(DiagnosticLocation {
            span: diagnostic.span,
            line: diagnostic.line,
        });
        for arg in &diagnostic.args {
            if is_volatile_for_diagnostic(diagnostic, &arg.name) {
                entry.2.push(DiagnosticKeyArg {
                    name: arg.name.clone(),
                    value: arg.value.clone(),
                });
            }
        }
    }
    grouped
        .into_iter()
        .map(|(key, (multiplicity, locations, mut volatile_args))| {
            volatile_args.sort();
            StructuredDiagnosticSummary {
                key,
                multiplicity,
                locations,
                volatile_args,
            }
        })
        .collect()
}

/// Compare two [`DiagnosticKey`] slices as exact multisets preserving multiplicity.
#[must_use]
pub fn compare_diagnostic_multisets(
    expected: &[DiagnosticKey],
    observed: &[DiagnosticKey],
) -> DiagnosticMultisetDiff {
    let mut exp_counts: BTreeMap<&DiagnosticKey, usize> = BTreeMap::new();
    for key in expected {
        *exp_counts.entry(key).or_insert(0) += 1;
    }
    let mut obs_counts: BTreeMap<&DiagnosticKey, usize> = BTreeMap::new();
    for key in observed {
        *obs_counts.entry(key).or_insert(0) += 1;
    }

    let mut missing = Vec::new();
    let mut extra = Vec::new();
    let mut count_mismatches = Vec::new();

    for (key, &expected_count) in &exp_counts {
        match obs_counts.get(key).copied() {
            None => missing.push(DiagnosticKeyCount {
                key: (*key).clone(),
                count: expected_count,
            }),
            Some(observed_count) if observed_count != expected_count => {
                count_mismatches.push(DiagnosticMultiplicityMismatch {
                    key: (*key).clone(),
                    expected_count,
                    observed_count,
                });
            }
            Some(_) => {}
        }
    }
    for (key, &observed_count) in &obs_counts {
        if !exp_counts.contains_key(key) {
            extra.push(DiagnosticKeyCount {
                key: (*key).clone(),
                count: observed_count,
            });
        }
    }

    let matches = missing.is_empty() && extra.is_empty() && count_mismatches.is_empty();
    DiagnosticMultisetDiff {
        matches,
        missing,
        extra,
        count_mismatches,
    }
}

const IO_PHASES: &[PhaseFamily] = &[PhaseFamily::Io];
const TOOL_PHASES: &[PhaseFamily] = &[PhaseFamily::Tool];
const LEX_PHASES: &[PhaseFamily] = &[PhaseFamily::Lex];
const PARSE_PHASES: &[PhaseFamily] = &[PhaseFamily::Parse];
const SEMANTIC_PHASES: &[PhaseFamily] = &[PhaseFamily::Semantic];
const MIR_PHASES: &[PhaseFamily] = &[PhaseFamily::Mir];
const CODEGEN_PHASES: &[PhaseFamily] = &[PhaseFamily::Codegen];
const LEX_PARSE_PHASES: &[PhaseFamily] = &[PhaseFamily::Lex, PhaseFamily::Parse];
const PARSE_SEMANTIC_PHASES: &[PhaseFamily] = &[PhaseFamily::Parse, PhaseFamily::Semantic];
const CODEGEN_SEMANTIC_PHASES: &[PhaseFamily] = &[PhaseFamily::Codegen, PhaseFamily::Semantic];

const IO_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::SourceReadFailed,
    DiagnosticId::StdinReadFailed,
    DiagnosticId::LoadFailed,
    DiagnosticId::LibraryLocalePackLoadFailed,
];

const TOOL_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::LocaleKeywordSuggestion,
    DiagnosticId::MixedScriptIdentifier,
    DiagnosticId::LocaleSpellingDeprecated,
    DiagnosticId::RadixAnnotationDeprecated,
    DiagnosticId::PackageBuildFailed,
    DiagnosticId::PackageFeatureNotYet,
    DiagnosticId::Unresolved,
    DiagnosticId::MissingFaberSection,
    DiagnosticId::SignedDocumentImmutable,
];

const CODEGEN_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::GoBareConversionInFailableContext,
    DiagnosticId::GoSizeValueUnbound,
    DiagnosticId::RustTypedHandledParseConversionNotYet,
];

const LEX_PARSE_DIAGNOSTIC_IDS: &[DiagnosticId] = &[DiagnosticId::AsciiOperatorRetired];

const PARSE_SEMANTIC_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::FieldLayoutInvalid,
    DiagnosticId::HeapArity,
    DiagnosticId::HeapDirection,
    DiagnosticId::PrefixNotRetired,
    DiagnosticId::RetiredNanValueSpelling,
    DiagnosticId::VarRetired,
];

const CODEGEN_SEMANTIC_DIAGNOSTIC_IDS: &[DiagnosticId] = &[DiagnosticId::CodegenUnsupportedNotYet];

#[rustfmt::skip]
const LEX_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::BidiControlCharacter, DiagnosticId::CStyleBlockComment, DiagnosticId::CStyleLineComment,
    DiagnosticId::EmptyRegexLiteral, DiagnosticId::FloatOverflow,
    DiagnosticId::FloatUnderflow, DiagnosticId::GuillemetIndentMismatch, DiagnosticId::HomoglyphDidYouMean,
    DiagnosticId::InlineHashAfterCode, DiagnosticId::InvalidBinaryNumber, DiagnosticId::InvalidFloatingPointNumber,
    DiagnosticId::InvalidHexadecimalNumber, DiagnosticId::InvalidInteger, DiagnosticId::InvalidOctalNumber,
    DiagnosticId::InvalidSuperscriptExponent, DiagnosticId::NewlineInAsciiLiteral, DiagnosticId::NewlineInStringLiteral,
    DiagnosticId::SuperscriptExponentOverflow,
    DiagnosticId::UnexpectedCharacter, DiagnosticId::UnknownEscape, DiagnosticId::UnterminatedAsciiLiteral,
    DiagnosticId::UnterminatedBacktickTemplateLiteral, DiagnosticId::UnterminatedBytesLiteral, DiagnosticId::UnterminatedCStyleBlockComment,
    DiagnosticId::UnterminatedGuillemetBlockStringLiteral, DiagnosticId::UnterminatedRegexLiteral, DiagnosticId::UnterminatedStringLiteral,
];

#[rustfmt::skip]
const PARSE_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::ArenaOnAnswerDecl, DiagnosticId::ArenaOnClosure, DiagnosticId::ArenaOnFunctionType,
    DiagnosticId::ArenaOnInterfaceMethod, DiagnosticId::ArenaOnKernelDecl, DiagnosticId::AssertElseRejected,
    DiagnosticId::AssertMessageParticle, DiagnosticId::BinderConstRetired, DiagnosticId::BindingTypeSlotRequired,
    DiagnosticId::BlockAbsent, DiagnosticId::CaptureOnFunctionDecl, DiagnosticId::CeilingFloorDelimiters,
    DiagnosticId::ComparisonAsciiRetired, DiagnosticId::ConditionalNested, DiagnosticId::ConversionViaMissingHint,
    DiagnosticId::CopyIntoChain, DiagnosticId::CursorAnnotationRetired, DiagnosticId::DefaultRequiresFailable,
    DiagnosticId::DoModifierRedundant, DiagnosticId::DotGlyphRetired, DiagnosticId::DuplicateKernelTier,
    DiagnosticId::ElseIfElseIf, DiagnosticId::ExpectedExpression, DiagnosticId::ExpectedKeyword,
    DiagnosticId::ExtremaGlyphRetired,
    DiagnosticId::ForLoopBareCommaSource, DiagnosticId::ForLoopBinderConversionRequiresName, DiagnosticId::ForLoopBinderIntroducerRequired,
    DiagnosticId::ForLoopBinderTypeBeforeName, DiagnosticId::ForLoopDuplicateFilter, DiagnosticId::ForLoopDuplicateUntil,
    DiagnosticId::ForLoopDuplicateWhile, DiagnosticId::ForLoopFromCommaClause, DiagnosticId::ForLoopMixedTerminationGuards,
    DiagnosticId::ForLoopSourceSortReduceUnbound, DiagnosticId::ForLoopUntilAfterFilter, DiagnosticId::ForLoopWhileAfterFilter,
    DiagnosticId::FormatChained, DiagnosticId::FormatSpecNotLiteral, DiagnosticId::FutureAnnotationRetired,
    DiagnosticId::ImpliedRangeInfinityRefused, DiagnosticId::IntTypeSpellingRetired, DiagnosticId::ItemListTrailingComma,
    DiagnosticId::JsonQuotedKey, DiagnosticId::JsonUnknownIdentifierValue, DiagnosticId::KernelFragmentModeRetired,
    DiagnosticId::KernelTierNotKernel, DiagnosticId::LockstepAndRetired, DiagnosticId::ModifierLiberRetired,
    DiagnosticId::NameHoleWritableRefused, DiagnosticId::NeqGlyphRetired, DiagnosticId::NullableTypeSuffixRetired,
    DiagnosticId::NumericWrapperRetired, DiagnosticId::OrderingGlyphRetired, DiagnosticId::ParamBitsArity, DiagnosticId::ParseReductionUnknownOperator,
    DiagnosticId::ParseResultMissingProgram, DiagnosticId::ParseSortUnknownDirection, DiagnosticId::ProbandumBodyEnd,
    DiagnosticId::ProbandumBodyStart, DiagnosticId::RangeBoundRequired, DiagnosticId::RangeStartRequired,
    DiagnosticId::RecoveryUsesExitArrow, DiagnosticId::ReduceUntilRefused, DiagnosticId::ReduceWhileRefused,
    DiagnosticId::ReductionBinderTypeBeforeName, DiagnosticId::ReductionCommaClause, DiagnosticId::ReductionLegacyHead,
    DiagnosticId::ReductionLockstepBinderArity, DiagnosticId::ReductionLockstepGroupRefused, DiagnosticId::ReductionLockstepRequiresBody,
    DiagnosticId::ReductionRequiresVia, DiagnosticId::RefBinderRefused, DiagnosticId::RefFieldRefused,
    DiagnosticId::RejectThrow, DiagnosticId::RequireThrow, DiagnosticId::RuntimeConstRetired,
    DiagnosticId::SinkIntoGlyphRetired, DiagnosticId::StaticMemberRetired, DiagnosticId::TestCaseOrSetup,
    DiagnosticId::TestModifierInteger, DiagnosticId::ThreadModeMissing, DiagnosticId::ThreadModeUnknown,
    DiagnosticId::TransposeGlyphRetired,
    DiagnosticId::UnderscoreNameRefused, DiagnosticId::UnderscoreNameSlotRetired, DiagnosticId::UnionRequiresVariant,
    DiagnosticId::UnknownKernelTier, DiagnosticId::WordsPagesAngleSyntaxRetired, DiagnosticId::WrongLocaleImportField,
    DiagnosticId::WrongLocaleKeyword, DiagnosticId::WrongLocaleType,
];

#[rustfmt::skip]
const SEMANTIC_DIAGNOSTIC_IDS: &[DiagnosticId] = &[
    DiagnosticId::AdRouteDuplicate, DiagnosticId::AnnotatioInvalidAttachment, DiagnosticId::AnnotatioUnknownContract,
    DiagnosticId::AnswerHandlerMultipleRoutes, DiagnosticId::AnswerHandlerNotTopLevelFunction, DiagnosticId::AnswerRouteReserved,
    DiagnosticId::ApudCoordinateShadowing, DiagnosticId::ArenaDoDeviceForbidden, DiagnosticId::ArenaExitTypeNotPromotable,
    DiagnosticId::ArenaGenericForbidden, DiagnosticId::ArenaInputTypeForbidden, DiagnosticId::ArenaMutNonScalarParam,
    DiagnosticId::ArenaMutReceiverForbidden, DiagnosticId::ArenaPostureForbidden, DiagnosticId::ArenaThreadForbidden,
    DiagnosticId::ArrayIndexMustBeInt, DiagnosticId::ArraySpreadRequiresList, DiagnosticId::AsciiLiteralTooLong,
    DiagnosticId::AssertConditionTypeMismatch, DiagnosticId::AssignThroughRef, DiagnosticId::AssignToFromParameter,
    DiagnosticId::AssignmentToConstField, DiagnosticId::AssignmentToConstMember, DiagnosticId::AssignmentTypeMismatch,
    DiagnosticId::AwaitBindRequiresAsyncContext, DiagnosticId::AxisReductionOutOfRange, DiagnosticId::BareBitsRequiresWidth,
    DiagnosticId::BitsArithmeticRefused, DiagnosticId::BitsConversionWidthMismatch, DiagnosticId::BitsLiteralOutOfRange,
    DiagnosticId::BitsOperandMismatch, DiagnosticId::BitsParamDefaultNotBits, DiagnosticId::BitsParamTypeArgNotBits,
    DiagnosticId::BitsViaClauseNotAllowed, DiagnosticId::BitsViaClauseRequired, DiagnosticId::BoundedAsciiRequiresExplicitTextConversion,
    DiagnosticId::BoundedBufferCapture, DiagnosticId::BoundedBufferNamedPlace, DiagnosticId::BreakInThreadBody,
    DiagnosticId::BreakOutsideBreakable, DiagnosticId::BytesLiteralInvalidCharacter, DiagnosticId::BytesLiteralOddDigitCount,
    DiagnosticId::BytesLiteralTemplateApplication, DiagnosticId::CallDefaultOnInfallibleCall, DiagnosticId::CallMarkerMismatch,
    DiagnosticId::CallMarkerMissing, DiagnosticId::CallMarkerOnReadOnly, DiagnosticId::CannotMoveWhileBorrowed,
    DiagnosticId::CapacityHoleRequiresSize, DiagnosticId::CapacityNeedsSize, DiagnosticId::CatchallArm,
    DiagnosticId::ClosureCaptureForbidden, DiagnosticId::CommonTypeMismatch, DiagnosticId::ComptimeCapturesLocal,
    DiagnosticId::ComptimeTypeParameter, DiagnosticId::ConstSharedIntoVar, DiagnosticId::ConstructionSourceTypeMismatch,
    DiagnosticId::ContinueOutsideLoop, DiagnosticId::ControlFlowFallthrough, DiagnosticId::ConversionViaBitsRetired,
    DiagnosticId::ConversionViaPolicyParamMismatch, DiagnosticId::ConversionViaUnknownHint, DiagnosticId::CopiaElementNotHashable,
    DiagnosticId::CopyIntoAlias, DiagnosticId::CopyIntoTargetImmutable, DiagnosticId::CopyIntoTargetNotStorage,
    DiagnosticId::CopyIntoTargetView, DiagnosticId::CopyIntoTypeMismatch, DiagnosticId::CopyIntoValueUsed,
    DiagnosticId::CopyNonduplicableMember, DiagnosticId::DecimalLiteralOutOfRange, DiagnosticId::DecimalRadixHintRejected,
    DiagnosticId::DoDeviceNested, DiagnosticId::DuplicateLiteral, DiagnosticId::DuplicateVariant,
    DiagnosticId::ElementwiseDivisionRequiresGlyph, DiagnosticId::ExplicitValueNeedsMarker, DiagnosticId::ExpressionTypeMismatch,
    DiagnosticId::ExpressionTypeMismatchArity, DiagnosticId::ExtendRequiresPlainList, DiagnosticId::FaberDirectiveInvalid,
    DiagnosticId::FailableCallRequiresHandler, DiagnosticId::FailableConversionRequiresHandler, DiagnosticId::FieldInitializerTypeMismatch,
    DiagnosticId::FieldIntoOwn, DiagnosticId::FloatParamDefaultNotFloat, DiagnosticId::FloatParamTypeArgNotFloat,
    DiagnosticId::FloatToIntegerRequiresRounding, DiagnosticId::ForLoopApudArityMismatch, DiagnosticId::ForLoopBinderClauseShapeMismatch,
    DiagnosticId::ForLoopLaneRangeRequiresZeroOrigin, DiagnosticId::ForLoopLockstepAtCoordinateCardinality, DiagnosticId::ForLoopLockstepBinderPatternUnsupported,
    DiagnosticId::ForLoopLockstepLengthMismatch, DiagnosticId::ForLoopLockstepLengthUnproven, DiagnosticId::ForLoopLockstepMapOrSetUnsupported,
    DiagnosticId::ForLoopLockstepSourceBinderArityMismatch, DiagnosticId::ForLoopLockstepSourceRequiresList, DiagnosticId::ForLoopLockstepTensorShapeUnproven,
    DiagnosticId::ForLoopLoop, DiagnosticId::ForLoopSourceNotIterable, DiagnosticId::ForLoopUntilMultiHeadRefused,
    DiagnosticId::ForLoopUntilThreadRefused, DiagnosticId::ForLoopWhileMultiHeadRefused, DiagnosticId::ForLoopWhileThreadRefused,
    DiagnosticId::FormatSpecMalformed, DiagnosticId::FormatSpecPartInvalid, DiagnosticId::FormatSpecPresetNotAllowed,
    DiagnosticId::FormatSpecPresetRequired, DiagnosticId::FormatTypeUnsupported, DiagnosticId::GenericTypeArgBound,
    DiagnosticId::GlyphCrossWidthMismatch, DiagnosticId::GlyphHadamardShapesMismatch, DiagnosticId::GlyphInnerDimMismatch,
    DiagnosticId::GlyphOperandsUnsupported, DiagnosticId::GlyphScalarOperand, DiagnosticId::GlyphTransposeRank1NoRowColumnDistinction,
    DiagnosticId::ImmutableSecondAssignment, DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver, DiagnosticId::ImplementsMethodSignatureMismatch,
    DiagnosticId::ImplementsMissingMethod, DiagnosticId::ImportConversionRequired, DiagnosticId::ImportModulePrivate,
    DiagnosticId::ImportTargetBound, DiagnosticId::InclusionOperandTypeMismatch, DiagnosticId::InclusionRequiresSet,
    DiagnosticId::IncompatibleTensorIndex, DiagnosticId::IndexIntoOwn, DiagnosticId::IndexProvablyOutOfBounds,
    DiagnosticId::IndexRangeNotContained, DiagnosticId::IndexingRequiresArrayOrMap, DiagnosticId::InferredMutPolicyValue,
    DiagnosticId::InitializerAnnotationMismatch, DiagnosticId::IntLiteralOutOfRange, DiagnosticId::IntegerParamTrueDivisionRefused,
    DiagnosticId::IntervalArity, DiagnosticId::IntervalBound, DiagnosticId::IntervalValueStepUnsupported,
    DiagnosticId::IntoPairUndefined, DiagnosticId::JsonDuplicateKey, DiagnosticId::JsonMapKeyMustBeString,
    DiagnosticId::KernelArgumentOverlap, DiagnosticId::KernelFloatWideningRequiresConversion, DiagnosticId::KernelHostCall,
    DiagnosticId::KernelHostEffect, DiagnosticId::KernelHostType, DiagnosticId::KernelNumericWidthRequired,
    DiagnosticId::KernelPrivateHostCall, DiagnosticId::KernelRawLaneId, DiagnosticId::KernelUnboundedListSize,
    DiagnosticId::KernelUnboundedLoop, DiagnosticId::LaneIndependenceUnproven, DiagnosticId::ListBitsWholeEqualityOnly,
    DiagnosticId::ListCapacityMismatch, DiagnosticId::ListCountNeedsSize, DiagnosticId::ListDivideRequiresGlyph,
    DiagnosticId::ListMultiplyRequiresGlyph, DiagnosticId::ListToStringUnsupported, DiagnosticId::LoopCollectionShapeChange,
    DiagnosticId::MainExitOutOfRange, DiagnosticId::MainExitRequiresInteger, DiagnosticId::MapArity,
    DiagnosticId::MapIndexTypeMismatch, DiagnosticId::MapKeyNotHashable, DiagnosticId::MatchPatternNotInClosedSet,
    DiagnosticId::MathWordShadowed, DiagnosticId::MatrixBracketCoordinateUnrepresentable, DiagnosticId::MatrixMultiplyRequiresGlyph,
    DiagnosticId::MemberPrivateCall, DiagnosticId::MemberPrivateConstruct, DiagnosticId::MemberPrivateRead,
    DiagnosticId::MemberPrivateWrite, DiagnosticId::MembershipOperandTypeMismatch, DiagnosticId::MembershipOperandUnresolved,
    DiagnosticId::MembershipRequiresCollection, DiagnosticId::MissingDirective, DiagnosticId::MissingRequiredStructField,
    DiagnosticId::MissingVariants, DiagnosticId::MixedTemplateActualsUnsupported, DiagnosticId::MixedTypeTestPatternUnsupported,
    DiagnosticId::ModularWordUnsignedWidthRequired, DiagnosticId::MovedInLoop, DiagnosticId::MovedNameCapturedByClosure,
    DiagnosticId::MutIntoOwn, DiagnosticId::MutTensorParamRebind, DiagnosticId::MutableBorrowConflict,
    DiagnosticId::MutatingReceiverThroughRef, DiagnosticId::NamespaceMissingExport, DiagnosticId::NondumFunctionForTarget,
    DiagnosticId::NumericAscriptionRequiresConversion, DiagnosticId::NumericFamilyCrossingRequiresConversion, DiagnosticId::NumericToBytesUnspecified,
    DiagnosticId::NumericValueEqualityOperandsRequired, DiagnosticId::OutputWordShadowed, DiagnosticId::OwnArgumentLoopBinder,
    DiagnosticId::OwnArgumentModuleConstant, DiagnosticId::OwnArgumentNotLocalBinding, DiagnosticId::OwnArgumentUnmarkedParameter,
    DiagnosticId::PageParamDefaultNotPage, DiagnosticId::PageParamTypeArgNotPage, DiagnosticId::PagesArithmeticRefused,
    DiagnosticId::PagesCountOutOfRange, DiagnosticId::PagesOperandMismatch, DiagnosticId::PagesOrderingRefused,
    DiagnosticId::PagesShiftRefused, DiagnosticId::ParamBitsExtentNotStatic, DiagnosticId::ParamBitsInvalidWidth,
    DiagnosticId::ParamIntInvalidWidth, DiagnosticId::PatternTypeMismatch, DiagnosticId::PayloadVariantRequiresConstructor,
    DiagnosticId::PolicyDomainDuplicateMember, DiagnosticId::PossiblyUninitialized, DiagnosticId::PostfixIncDecIntOperand,
    DiagnosticId::ProtectedReserved, DiagnosticId::PureCaptureMutationForbidden, DiagnosticId::PureHostEffectForbidden,
    DiagnosticId::PureImpureCallForbidden, DiagnosticId::RadixTypeBoundedParam, DiagnosticId::RangedListBoundNegative,
    DiagnosticId::RangedListBoundNotConstant, DiagnosticId::RangedListLengthOutOfRange, DiagnosticId::RangedListPolicyWord,
    DiagnosticId::RangedListRangeEmpty, DiagnosticId::RangedPolicyBoundNotConstant, DiagnosticId::RangedPolicyBoundValueName,
    DiagnosticId::RangedPolicyFloatBoundIntegerWidth, DiagnosticId::RangedPolicyRangeEmpty, DiagnosticId::RangedPolicyRangeOutsideWidth,
    DiagnosticId::RangedPolicyUnsignedNegativeBound, DiagnosticId::RangedPolicyWidthUnsupported, DiagnosticId::RangedPolicyWordRequired,
    DiagnosticId::ReadonlyMutParamForbidden, DiagnosticId::ReadonlyMutationForbidden, DiagnosticId::RecoveryTypeMismatch,
    DiagnosticId::ReductionBodyEffect, DiagnosticId::ReductionCarryBareReturn, DiagnosticId::ReductionCarryBreakRefused,
    DiagnosticId::ReductionCarryContinueRefused, DiagnosticId::ReductionCarryFallthrough, DiagnosticId::ReductionCarryNextType,
    DiagnosticId::ReductionFirstRequiresBody, DiagnosticId::ReductionGroupOpUnsupported, DiagnosticId::ReductionGroupRankMismatch,
    DiagnosticId::ReductionLaneRequiresBody, DiagnosticId::ReductionLaneRequiresKernelKernel, DiagnosticId::ReductionLockstepShapeUnproven,
    DiagnosticId::ReductionLockstepUnsupported, DiagnosticId::ReductionParamRequiresExpectedType, DiagnosticId::ReductionRangeSourceApud,
    DiagnosticId::ReductionRangeSourceGrouped, DiagnosticId::ReductionRangeSourceLane, DiagnosticId::ReductionRangeSourcePositional,
    DiagnosticId::ReductionRangeSourceRequiresBody, DiagnosticId::ReductionRequiresShapedIterable, DiagnosticId::ReductionStopInClosure,
    DiagnosticId::ReductionStopInLane, DiagnosticId::ReductionStopOutsideCarried, DiagnosticId::ReductionTermTypeNotBool,
    DiagnosticId::ReductionTermTypeNotScalar, DiagnosticId::ReductionUnknownOperator, DiagnosticId::RefIntoOwn,
    DiagnosticId::RefToMutOrOwnPosition, DiagnosticId::RefViewEscapeClosure, DiagnosticId::RefViewEscapeReturn,
    DiagnosticId::RefViewEscapeStore, DiagnosticId::RethrowInRecovery, DiagnosticId::ReturnInThreadBody,
    DiagnosticId::ReturnOutsideFunction, DiagnosticId::ReturnThreadInNestedBody, DiagnosticId::ReturnThreadOutsideLane,
    DiagnosticId::ReturnThreadWithValue, DiagnosticId::RuntimeConversion, DiagnosticId::ScalarAccessMarker,
    DiagnosticId::ScanExclusiveExtremumUnsupported, DiagnosticId::ScanGroupDomainUnbounded, DiagnosticId::ScanOperatorUnsupported,
    DiagnosticId::ScanUnknownOperator, DiagnosticId::SelectiveImportMissingMember, DiagnosticId::SemanticArgumentTypeMismatch,
    DiagnosticId::SemanticAtomicElement, DiagnosticId::SemanticCalleeNotCallable012, DiagnosticId::SemanticGradientExpressionUnsupported,
    DiagnosticId::SemanticIntegerOperandRequired011, DiagnosticId::SemanticNumericArithmeticOperandsIdentical011, DiagnosticId::SemanticNumericOperandsRequired011,
    DiagnosticId::SemanticRangeStepMustBeNumeric011, DiagnosticId::SemanticRemovedDecimalWidthD32008, DiagnosticId::SemanticResultMissingAccessFacts,
    DiagnosticId::SemanticResultMissingHir, DiagnosticId::SemanticUseAfterMove050, DiagnosticId::ShadowedVariable,
    DiagnosticId::ShapedCompareElementTypeMismatch, DiagnosticId::ShapedCompareFamilyMismatch, DiagnosticId::ShapedCompareNumericElementRequired,
    DiagnosticId::ShapedCompareRequiresShaped, DiagnosticId::ShapedCompareShapeMismatch, DiagnosticId::SharedIntoOwn,
    DiagnosticId::ShiftCountNegative, DiagnosticId::SignedParamDefaultNotSigned, DiagnosticId::SignedParamTypeArgNotSigned,
    DiagnosticId::SinkIntoItemTypeMismatch, DiagnosticId::SizeMarkerRequired, DiagnosticId::SliceViewSizeNotStatic,
    DiagnosticId::SliceViewSizeRequired, DiagnosticId::SortRefRequiresMap, DiagnosticId::SortSourceUnordered,
    DiagnosticId::SortTensorUnsupported, DiagnosticId::SortUnknownDirection, DiagnosticId::SortedKeyRetired,
    DiagnosticId::SpaceDuplicateAxis, DiagnosticId::SpaceMappingClosureUnproven, DiagnosticId::SpaceRelationNotProvable,
    DiagnosticId::SparsaElementNotNumeric, DiagnosticId::SparsaTensorShapeMismatch, DiagnosticId::StaticAllocationForbidden,
    DiagnosticId::StaticAsyncForbidden, DiagnosticId::StaticCallForbidden, DiagnosticId::StaticCaptureForbidden,
    DiagnosticId::StoreConstantOutOfRange, DiagnosticId::StringIndexMustBeIntOrRange, DiagnosticId::StringLiteralTooLong,
    DiagnosticId::StringToListUnsupported, DiagnosticId::TargetedControlCrossesBoundary, DiagnosticId::TargetedControlGroupMismatch,
    DiagnosticId::TargetedControlUnknownCoordinate, DiagnosticId::TemplateApplicationArityMismatch, DiagnosticId::TemplateHoleIndexGap,
    DiagnosticId::TemplateTypeArgs, DiagnosticId::TensorEdgePolicyCapture, DiagnosticId::TensorElementUnbounded,
    DiagnosticId::TensorFormataElementCountMismatch, DiagnosticId::TensorMultiplyRequiresGlyph, DiagnosticId::TensorViewEscape,
    DiagnosticId::ThrowRequiresAlternateExit, DiagnosticId::TopLevelStatementBesideEntry, DiagnosticId::TransferSinkRetired,
    DiagnosticId::TypeAliasCycle, DiagnosticId::TypeMismatch, DiagnosticId::UnboundedRangeDescendingEndRetired,
    DiagnosticId::UnboundedRangeInclusiveRefused, DiagnosticId::UnboundedRangeOutsideLoop, DiagnosticId::UnfillableTemplateHole,
    DiagnosticId::UnionMembersDifferOnlyInPolicy, DiagnosticId::UnknownDirective, DiagnosticId::UnknownField,
    DiagnosticId::UnknownIdentifier, DiagnosticId::UnknownLibraryModule, DiagnosticId::UnknownMethod,
    DiagnosticId::UnknownTemplateHoleLabel, DiagnosticId::UnknownType, DiagnosticId::UnknownVariant,
    DiagnosticId::UnmarkedIntoOwn, DiagnosticId::UnsignedParamDefaultNotUnsigned, DiagnosticId::UnsignedParamNegationRefused,
    DiagnosticId::UnsignedParamTypeArgNotUnsigned, DiagnosticId::UnsupportedConversion, DiagnosticId::UseAfterOwn,
    DiagnosticId::UseWhileMutablyBorrowed, DiagnosticId::VariantParentAmbiguousInTypeTest, DiagnosticId::VariantPatternArityMismatch,
    DiagnosticId::VectorMultiplyRequiresGlyph, DiagnosticId::VectorWidthNeedsSize, DiagnosticId::VerteSourceNotConstructor,
    DiagnosticId::WordConversionRecoveryUnsupported, DiagnosticId::WordParamDefaultNotWord, DiagnosticId::WordParamTypeArgNotWord,
    DiagnosticId::WordsCountOutOfRange, DiagnosticId::WriteWhileBorrowed, DiagnosticId::WrongNumberOfArguments,
    DiagnosticId::YieldRequiresGenerator,
];

fn legacy_code_phase_map() -> &'static BTreeMap<&'static str, PhaseFamily> {
    static MAP: OnceLock<BTreeMap<&'static str, PhaseFamily>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = BTreeMap::new();
        for &kind in catalog_syntax::LEX_ERROR_KINDS {
            map.insert(catalog_syntax::lex_spec(kind).code, PhaseFamily::Lex);
        }
        for &kind in catalog_syntax::PARSE_ERROR_KINDS {
            map.insert(catalog_syntax::parse_spec(kind).code, PhaseFamily::Parse);
        }
        for &kind in catalog_semantic::SEMANTIC_ERROR_KINDS {
            map.insert(
                catalog_semantic::semantic_spec(kind).code,
                PhaseFamily::Semantic,
            );
        }
        for &kind in catalog_semantic::WARNING_KINDS {
            let spec = catalog_semantic::semantic_spec(
                radix::module::diagnostics::SemanticErrorKind::Warning(kind),
            );
            map.insert(spec.code, PhaseFamily::Semantic);
        }
        map
    })
}

fn diagnostic_id_phase_map() -> &'static BTreeMap<DiagnosticId, &'static [PhaseFamily]> {
    static MAP: OnceLock<BTreeMap<DiagnosticId, &'static [PhaseFamily]>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = BTreeMap::new();
        for &id in IO_DIAGNOSTIC_IDS {
            map.insert(id, IO_PHASES);
        }
        for &id in TOOL_DIAGNOSTIC_IDS {
            map.insert(id, TOOL_PHASES);
        }
        for &id in LEX_DIAGNOSTIC_IDS {
            map.insert(id, LEX_PHASES);
        }
        for &id in PARSE_DIAGNOSTIC_IDS {
            map.insert(id, PARSE_PHASES);
        }
        for &id in SEMANTIC_DIAGNOSTIC_IDS {
            map.insert(id, SEMANTIC_PHASES);
        }
        for &id in CODEGEN_DIAGNOSTIC_IDS {
            map.insert(id, CODEGEN_PHASES);
        }
        for &id in LEX_PARSE_DIAGNOSTIC_IDS {
            map.insert(id, LEX_PARSE_PHASES);
        }
        for &id in PARSE_SEMANTIC_DIAGNOSTIC_IDS {
            map.insert(id, PARSE_SEMANTIC_PHASES);
        }
        for &id in CODEGEN_SEMANTIC_DIAGNOSTIC_IDS {
            map.insert(id, CODEGEN_SEMANTIC_PHASES);
        }
        map
    })
}

/// Resolve all authoritative allowed [`PhaseFamily`] values for a canonical diagnostic token.
///
/// Legacy `CODE:issue` tokens are resolved from the compiler's exported syntax and semantic
/// catalogs (`radix::module::semantic::{catalog_syntax, catalog_semantic}`) plus explicit
/// envelope prefixes (`MIR`, `CODEGEN`, `IO`, `LOCALE`, `PKG`, `TOOL`). Flat `[EWI]nnnn` codes
/// are resolved via `radix::module::diagnostics::lookup_by_code` against the authoritative
/// emit-site phase table; unmapped codes return `None` and callers must fail closed.
#[must_use]
pub fn expected_phase_families(token: &str) -> Option<&'static [PhaseFamily]> {
    if is_flat_diagnostic_code(token) {
        let entry = lookup_by_code(token)?;
        return phase_families_for_diagnostic_id(entry.id);
    }
    let code = token
        .split_once(':')
        .map_or(token, |(prefix, _)| prefix)
        .to_ascii_uppercase();
    if let Some(&family) = legacy_code_phase_map().get(code.as_str()) {
        return Some(single_phase_slice(family));
    }
    if code.starts_with("MIR") {
        Some(MIR_PHASES)
    } else if code.starts_with("CODEGEN") {
        Some(CODEGEN_PHASES)
    } else if code.starts_with("IO") {
        Some(IO_PHASES)
    } else if code.starts_with("LOCALE") || code.starts_with("PKG") || code.starts_with("TOOL") {
        Some(TOOL_PHASES)
    } else {
        None
    }
}

/// Resolve the primary expected [`PhaseFamily`] for a canonical diagnostic token when
/// determinable.
///
/// Multi-phase diagnostics return their first allowed phase family; callers checking phase
/// compatibility should use [`expected_phase_families`] so every valid emit phase is accepted.
/// Unmapped tokens return `None`.
#[must_use]
pub fn expected_phase_family(token: &str) -> Option<PhaseFamily> {
    expected_phase_families(token).and_then(|phases| phases.first().copied())
}

const fn single_phase_slice(family: PhaseFamily) -> &'static [PhaseFamily] {
    match family {
        PhaseFamily::Io => IO_PHASES,
        PhaseFamily::Lex => LEX_PHASES,
        PhaseFamily::Parse => PARSE_PHASES,
        PhaseFamily::Semantic => SEMANTIC_PHASES,
        PhaseFamily::Mir => MIR_PHASES,
        PhaseFamily::Codegen => CODEGEN_PHASES,
        PhaseFamily::Tool => TOOL_PHASES,
    }
}

/// Map central-registry [`DiagnosticId`] variants onto their authoritative allowed
/// [`PhaseFamily`] slice based on compiler emit sites.
///
/// Never infers phase from numeric code ranges.
fn phase_families_for_diagnostic_id(id: DiagnosticId) -> Option<&'static [PhaseFamily]> {
    if let Some(&phases) = diagnostic_id_phase_map().get(&id) {
        return Some(phases);
    }
    let name = id.name();
    if name.starts_with("Mir") || name.starts_with("UnsupportedMirLowering") {
        return Some(MIR_PHASES);
    }
    if name.starts_with("Codegen")
        || matches!(
            RefusalClass::from_diagnostic_id(id),
            Some(RefusalClass::NotYet | RefusalClass::Never)
        )
    {
        return Some(CODEGEN_PHASES);
    }
    None
}

/// Judge one corpus case outcome from its inventory record, captured reference row, and optional
/// normalization outcome.
#[must_use]
pub fn judge_case_outcome(
    inv: &InventoryEntry,
    reference: &ReferenceEntry,
    normalization: Option<&NormalizationOutcomeInput>,
) -> JudgedCaseOutcome {
    judge_case_outcome_with_phases(inv, reference, normalization, None)
}

/// Judge one corpus case outcome with optional caller-supplied expected phase families per token.
#[must_use]
pub fn judge_case_outcome_with_phases(
    inv: &InventoryEntry,
    reference: &ReferenceEntry,
    normalization: Option<&NormalizationOutcomeInput>,
    expected_phases: Option<&BTreeMap<String, PhaseFamily>>,
) -> JudgedCaseOutcome {
    let source_error_diags: Vec<RecordedDiagnostic> = reference
        .source_diagnostics
        .iter()
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();
    let post_source_error_diags: Vec<RecordedDiagnostic> = reference
        .post_source_diagnostics
        .iter()
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();
    let norm_diags: Vec<RecordedDiagnostic> = normalization
        .map(|norm| norm.diagnostics.clone())
        .unwrap_or_default();
    let norm_error_diags: Vec<RecordedDiagnostic> = norm_diags
        .iter()
        .filter(|diag| is_error_severity(diag))
        .cloned()
        .collect();

    let warnings: Vec<RecordedDiagnostic> = reference
        .source_diagnostics
        .iter()
        .chain(reference.post_source_diagnostics.iter())
        .chain(norm_diags.iter())
        .filter(|diag| is_warning_or_info(diag))
        .cloned()
        .collect();

    let source_errors = summarize_diagnostics(&source_error_diags);
    let post_source_errors = summarize_diagnostics(&post_source_error_diags);
    let normalization_errors = summarize_diagnostics(&norm_error_diags);
    let normalization_status = normalization.map(|norm| norm.status);

    let mut outcome_row = JudgedCaseOutcome {
        schema: OUTCOME_SCHEMA_VERSION,
        path: inv.path.clone(),
        case_id: inv.case_id.clone(),
        input_sha256: inv.input_sha256.clone(),
        locale: inv.locale.clone(),
        outcome: OutcomeKind::InfrastructureFailure,
        reason: None,
        refusal_class: None,
        reference_status: reference.status,
        reference_stage: reference.stage,
        normalization_status,
        bound_target: inv.bound_target.clone(),
        expected_reject_tokens: Vec::new(),
        ignored_target_overrides: BTreeMap::new(),
        reject_checks: Vec::new(),
        source_errors,
        post_source_errors,
        normalization_errors,
        warnings,
        source_diagnostics: reference.source_diagnostics.clone(),
        post_source_diagnostics: reference.post_source_diagnostics.clone(),
        normalization_diagnostics: norm_diags,
    };

    let expectations = match resolve_source_expectations(inv) {
        Ok(expectations) => expectations,
        Err(error) => {
            outcome_row.outcome = OutcomeKind::InfrastructureFailure;
            outcome_row.reason = Some(format!("failed to resolve source expectations: {error}"));
            return outcome_row;
        }
    };
    outcome_row.bound_target = expectations.bound_target;
    outcome_row
        .expected_reject_tokens
        .clone_from(&expectations.expected_reject_tokens);
    outcome_row.ignored_target_overrides = expectations.ignored_target_overrides;

    if inv.path != reference.path || inv.input_sha256 != reference.input_sha256 {
        outcome_row.outcome = OutcomeKind::InfrastructureFailure;
        outcome_row.reason = Some(format!(
            "inventory/reference identity mismatch: inv=({}, {}) ref=({}, {})",
            inv.path, inv.input_sha256, reference.path, reference.input_sha256
        ));
        return outcome_row;
    }

    let expected_tokens = &outcome_row.expected_reject_tokens;

    if reference.test_only || reference.status == ReferenceStatus::TestOnlyDeferred {
        let (kind, reason) = classify_test_only(normalization, &norm_error_diags, expected_tokens);
        outcome_row.outcome = kind;
        outcome_row.reason = Some(reason);
        return outcome_row;
    }

    if reference.status == ReferenceStatus::Emitted {
        let (kind, reason) = classify_emitted(
            &post_source_error_diags,
            normalization,
            &norm_error_diags,
            expected_tokens,
        );
        outcome_row.outcome = kind;
        outcome_row.reason = reason;
        return outcome_row;
    }

    // Reference status is Failed. Separate stage families explicitly.
    match reference.stage {
        ReferenceStage::Emit | ReferenceStage::CommentPreserve | ReferenceStage::Revalidate => {
            outcome_row.outcome = OutcomeKind::InfrastructureFailure;
            let suffix = if expected_tokens.is_empty() {
                String::new()
            } else {
                format!(
                    " (cannot credit expected reject token(s): {})",
                    expected_tokens.join(", ")
                )
            };
            outcome_row.reason = Some(format!(
                "post-source failure at stage {}{suffix}",
                reference.stage.as_str()
            ));
            outcome_row
        }
        ReferenceStage::Io => {
            outcome_row.outcome = OutcomeKind::MissingContext;
            outcome_row.reason = Some("source I/O failure during reference capture".to_owned());
            outcome_row
        }
        ReferenceStage::Complete | ReferenceStage::TestOnly => {
            outcome_row.outcome = OutcomeKind::InfrastructureFailure;
            outcome_row.reason = Some(format!(
                "inconsistent failed reference row at stage {}",
                reference.stage.as_str()
            ));
            outcome_row
        }
        ReferenceStage::Prepare | ReferenceStage::SourceAnalysis => {
            if source_error_diags.is_empty() {
                outcome_row.outcome = OutcomeKind::InfrastructureFailure;
                outcome_row.reason = Some(format!(
                    "failed reference row at stage {} carried no error diagnostics",
                    reference.stage.as_str()
                ));
                return outcome_row;
            }
            if !expected_tokens.is_empty() {
                let (kind, reason, refusal_class, checks) = judge_expected_source_reject(
                    expected_tokens,
                    &source_error_diags,
                    &post_source_error_diags,
                    normalization,
                    expected_phases,
                );
                outcome_row.outcome = kind;
                outcome_row.reason = Some(reason);
                outcome_row.refusal_class = refusal_class;
                outcome_row.reject_checks = checks;
                return outcome_row;
            }
            let (kind, reason, refusal_class) = classify_unexpected_source_error(
                &source_error_diags,
                reference.stage,
                normalization,
            );
            outcome_row.outcome = kind;
            outcome_row.reason = Some(reason);
            outcome_row.refusal_class = refusal_class;
            outcome_row
        }
    }
}

/// Classify a deferred test-only row with optional normalization outcome.
fn classify_test_only(
    normalization: Option<&NormalizationOutcomeInput>,
    norm_error_diags: &[RecordedDiagnostic],
    expected_tokens: &[String],
) -> (OutcomeKind, String) {
    let Some(norm) = normalization else {
        return (
            OutcomeKind::UnsupportedDocument,
            "test_only_deferred".to_owned(),
        );
    };
    match norm.status {
        NormalizationStatus::HeaderOnly | NormalizationStatus::UnsupportedDocument => (
            OutcomeKind::UnsupportedDocument,
            norm.reason
                .clone()
                .unwrap_or_else(|| "unsupported test-only document".to_owned()),
        ),
        NormalizationStatus::Failed | NormalizationStatus::HarnessFailure => (
            OutcomeKind::InfrastructureFailure,
            norm.reason
                .clone()
                .unwrap_or_else(|| format!("normalization failed at stage {}", norm.stage)),
        ),
        NormalizationStatus::Succeeded => {
            if !norm_error_diags.is_empty() {
                (
                    OutcomeKind::InfrastructureFailure,
                    "normalization reported succeeded with error diagnostics".to_owned(),
                )
            } else if !expected_tokens.is_empty() {
                (
                    OutcomeKind::UnexpectedAccept,
                    format!(
                        "expected reject token(s) {} but test-only input succeeded",
                        expected_tokens.join(", ")
                    ),
                )
            } else {
                (
                    OutcomeKind::Emitted,
                    "test-only input normalized cleanly".to_owned(),
                )
            }
        }
    }
}

/// Classify an emitted reference row, ensuring normalization or post-source errors always surface
/// as discrepancies and never as `ExpectedReject` or `Emitted`.
fn classify_emitted(
    post_source_error_diags: &[RecordedDiagnostic],
    normalization: Option<&NormalizationOutcomeInput>,
    norm_error_diags: &[RecordedDiagnostic],
    expected_tokens: &[String],
) -> (OutcomeKind, Option<String>) {
    if !post_source_error_diags.is_empty() {
        return (
            OutcomeKind::InfrastructureFailure,
            Some("emitted row carried post-source error diagnostics".to_owned()),
        );
    }
    if let Some(norm) = normalization {
        match norm.status {
            NormalizationStatus::HeaderOnly | NormalizationStatus::UnsupportedDocument => {
                return (
                    OutcomeKind::UnsupportedDocument,
                    Some(
                        norm.reason
                            .clone()
                            .unwrap_or_else(|| format!("unsupported document at {}", norm.stage)),
                    ),
                );
            }
            NormalizationStatus::Failed | NormalizationStatus::HarnessFailure => {
                return (
                    OutcomeKind::InfrastructureFailure,
                    Some(norm.reason.clone().unwrap_or_else(|| {
                        format!("normalization failed at stage {}", norm.stage)
                    })),
                );
            }
            NormalizationStatus::Succeeded => {
                if !norm_error_diags.is_empty() {
                    return (
                        OutcomeKind::InfrastructureFailure,
                        Some(format!(
                            "normalization reported succeeded at stage {} with error diagnostics",
                            norm.stage
                        )),
                    );
                }
            }
        }
    }
    if !expected_tokens.is_empty() {
        return (
            OutcomeKind::UnexpectedAccept,
            Some(format!(
                "expected source rejection ({}) but frontend emitted output",
                expected_tokens.join(", ")
            )),
        );
    }
    (OutcomeKind::Emitted, None)
}

/// Evaluate expected source reject tokens against source-phase errors only, enforcing phase
/// compatibility and reusing `crate::judge_reject_diagnostic_tokens`.
fn judge_expected_source_reject(
    expected_tokens: &[String],
    source_error_diags: &[RecordedDiagnostic],
    post_source_error_diags: &[RecordedDiagnostic],
    normalization: Option<&NormalizationOutcomeInput>,
    expected_phases: Option<&BTreeMap<String, PhaseFamily>>,
) -> (
    OutcomeKind,
    String,
    Option<String>,
    Vec<ExpectedRejectDetail>,
) {
    if let Some(norm) = normalization
        && matches!(
            norm.status,
            NormalizationStatus::Failed | NormalizationStatus::HarnessFailure
        )
    {
        return (
            OutcomeKind::InfrastructureFailure,
            norm.reason.clone().unwrap_or_else(|| {
                format!("normalization failure at {} on reject case", norm.stage)
            }),
            None,
            Vec::new(),
        );
    }

    let source_token_bag = format_diagnostic_token_bag(source_error_diags);
    let baseline_verdict =
        judge_reject_diagnostic_tokens(expected_tokens, false, &source_token_bag);

    let mut details = Vec::with_capacity(expected_tokens.len());
    let mut failures = Vec::new();

    for token in expected_tokens {
        let expected_families: Option<&[PhaseFamily]> = expected_phases
            .and_then(|map| map.get(token).copied())
            .map(single_phase_slice)
            .or_else(|| expected_phase_families(token));
        let expected_phase = expected_families.and_then(|families| families.first().copied());

        let matching_source: Vec<&RecordedDiagnostic> = source_error_diags
            .iter()
            .filter(|diag| diagnostic_matches_token(diag, token))
            .collect();

        if expected_families.is_none() {
            let observed = matching_source.first().copied().or_else(|| {
                post_source_error_diags
                    .iter()
                    .find(|diag| diagnostic_matches_token(diag, token))
            });
            details.push(ExpectedRejectDetail {
                token: token.clone(),
                expected_phase: None,
                matched_phase: observed.map(|diag| diag.phase.clone()),
                matched_code: observed.and_then(|diag| diag.code.clone()),
                status: TokenMatchStatus::UnmappedPhase,
            });
            failures.push(format!("{token}: unmapped expected phase (fail-closed)"));
            continue;
        }

        if let Some(matched) = matching_source
            .iter()
            .find(|diag| phase_is_compatible(expected_families, &diag.phase))
        {
            details.push(ExpectedRejectDetail {
                token: token.clone(),
                expected_phase,
                matched_phase: Some(matched.phase.clone()),
                matched_code: matched.code.clone(),
                status: TokenMatchStatus::Matched,
            });
            continue;
        }

        if let Some(wrong_phase_diag) = matching_source.first() {
            details.push(ExpectedRejectDetail {
                token: token.clone(),
                expected_phase,
                matched_phase: Some(wrong_phase_diag.phase.clone()),
                matched_code: wrong_phase_diag.code.clone(),
                status: TokenMatchStatus::WrongPhase,
            });
            failures.push(format!(
                "{token}: wrong phase '{}' (expected {})",
                wrong_phase_diag.phase,
                format_expected_phases(expected_families)
            ));
            continue;
        }

        if let Some(post_diag) = post_source_error_diags
            .iter()
            .find(|diag| diagnostic_matches_token(diag, token))
        {
            details.push(ExpectedRejectDetail {
                token: token.clone(),
                expected_phase,
                matched_phase: Some(post_diag.phase.clone()),
                matched_code: post_diag.code.clone(),
                status: TokenMatchStatus::PostSourceOnly,
            });
            failures.push(format!(
                "{token}: appeared only in post-source diagnostics (phase '{}')",
                post_diag.phase
            ));
            continue;
        }

        details.push(ExpectedRejectDetail {
            token: token.clone(),
            expected_phase,
            matched_phase: None,
            matched_code: None,
            status: TokenMatchStatus::Missing,
        });
        failures.push(format!("{token}: missing from source diagnostics"));
    }

    if !failures.is_empty() {
        return (
            OutcomeKind::UnexpectedReject,
            format!("expected source reject mismatch: {}", failures.join("; ")),
            None,
            details,
        );
    }

    if let Some((verdict, reason, refusal_class)) = baseline_verdict {
        if verdict == "refused" {
            return (
                OutcomeKind::ExpectedReject,
                reason.unwrap_or_else(|| expected_tokens.join(", ")),
                refusal_class.map(|class| class.label().to_owned()),
                details,
            );
        }
        return (
            OutcomeKind::UnexpectedReject,
            reason.unwrap_or_else(|| "reject token check failed".to_owned()),
            None,
            details,
        );
    }

    (
        OutcomeKind::UnexpectedReject,
        "expected reject check returned no verdict".to_owned(),
        None,
        details,
    )
}

/// Classify a source-phase failure on a positive case into `UnsupportedDocument`,
/// `MissingContext`, `CapabilityRefusal`, or `UnexpectedReject`.
fn classify_unexpected_source_error(
    source_error_diags: &[RecordedDiagnostic],
    stage: ReferenceStage,
    normalization: Option<&NormalizationOutcomeInput>,
) -> (OutcomeKind, String, Option<String>) {
    if let Some(norm) = normalization
        && matches!(
            norm.status,
            NormalizationStatus::Failed | NormalizationStatus::HarnessFailure
        )
    {
        return (
            OutcomeKind::InfrastructureFailure,
            norm.reason.clone().unwrap_or_else(|| {
                format!(
                    "normalization failure at stage {} combined with source failure",
                    norm.stage
                )
            }),
            None,
        );
    }

    for diag in source_error_diags {
        if let Some(id) = resolve_diagnostic_id(diag)
            && matches!(
                id,
                DiagnosticId::SignedDocumentImmutable | DiagnosticId::MissingFaberSection
            )
        {
            return (
                OutcomeKind::UnsupportedDocument,
                format!("unsupported document diagnostic {}", id.code()),
                None,
            );
        }
    }

    for diag in source_error_diags {
        if diag.phase == "io" {
            return (
                OutcomeKind::MissingContext,
                "missing context (io phase error)".to_owned(),
                None,
            );
        }
        if let Some(id) = resolve_diagnostic_id(diag)
            && matches!(
                id,
                DiagnosticId::SourceReadFailed
                    | DiagnosticId::StdinReadFailed
                    | DiagnosticId::LoadFailed
                    | DiagnosticId::LibraryLocalePackLoadFailed
            )
        {
            return (
                OutcomeKind::MissingContext,
                format!("missing context diagnostic {}", id.code()),
                None,
            );
        }
    }

    for diag in source_error_diags {
        if let Some(id) = resolve_diagnostic_id(diag)
            && let Some(class) = RefusalClass::from_diagnostic_id(id)
        {
            return (
                OutcomeKind::CapabilityRefusal,
                format!("capability refusal {} ({})", id.code(), class.label()),
                Some(class.label().to_owned()),
            );
        }
    }

    let first_label = source_error_diags
        .first()
        .and_then(|diag| diag.code.as_deref().or(diag.diagnostic_id.as_deref()))
        .unwrap_or("unknown");
    (
        OutcomeKind::UnexpectedReject,
        format!(
            "unexpected source error at stage {} ({first_label})",
            stage.as_str()
        ),
        None,
    )
}

/// Match one structured diagnostic against an expected canonical token without reading prose.
fn diagnostic_matches_token(diag: &RecordedDiagnostic, expected: &str) -> bool {
    if let Some(code) = diag.code.as_deref() {
        if diagnostic_tokens_match(expected, code) {
            return true;
        }
        if let Some(issue) = diag.issue.as_deref() {
            let legacy = format!("{code}:{issue}");
            if diagnostic_tokens_match(expected, &legacy) {
                return true;
            }
        }
    }
    if let Some(id_text) = diag.diagnostic_id.as_deref()
        && diagnostic_tokens_match(expected, id_text)
    {
        return true;
    }
    false
}

/// Check strict phase-family compatibility between expected phase families and an observed phase
/// label. Fails closed when `expected` is `None`.
fn phase_is_compatible(expected: Option<&[PhaseFamily]>, observed_phase: &str) -> bool {
    let Some(observed) = PhaseFamily::from_phase(observed_phase) else {
        return false;
    };
    let Some(expected_families) = expected else {
        return false;
    };
    expected_families.contains(&observed)
}

fn format_expected_phases(expected: Option<&[PhaseFamily]>) -> String {
    match expected {
        Some(families) if !families.is_empty() => families
            .iter()
            .map(|family| family.as_str())
            .collect::<Vec<_>>()
            .join("|"),
        _ => "unmapped".to_owned(),
    }
}

/// Render structured diagnostic codes/issues (never localized prose) for
/// `crate::judge_reject_diagnostic_tokens`.
fn format_diagnostic_token_bag(diagnostics: &[RecordedDiagnostic]) -> String {
    let mut tokens = Vec::new();
    for diag in diagnostics {
        if let Some(code) = diag.code.as_deref() {
            tokens.push(code.to_owned());
            if let Some(issue) = diag.issue.as_deref() {
                tokens.push(format!("{code}:{issue}"));
            }
        }
        if let Some(id_text) = diag.diagnostic_id.as_deref() {
            tokens.push(id_text.to_owned());
        }
    }
    tokens.join(" ")
}

/// Resolve a [`DiagnosticId`] from a recorded diagnostic's `diagnostic_id` or `code` fields.
fn resolve_diagnostic_id(diag: &RecordedDiagnostic) -> Option<DiagnosticId> {
    diag.diagnostic_id
        .as_deref()
        .and_then(DiagnosticId::from_code)
        .or_else(|| diag.code.as_deref().and_then(DiagnosticId::from_code))
}

fn is_error_severity(diag: &RecordedDiagnostic) -> bool {
    diag.severity == "error"
}

fn is_warning_or_info(diag: &RecordedDiagnostic) -> bool {
    diag.severity == "warning" || diag.severity == "info"
}
