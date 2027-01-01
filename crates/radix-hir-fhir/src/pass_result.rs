//! Authoritative validation boundary for HIR pass outputs and admitted semantic deltas.
//!
//! External pass subprocesses (`+++ sexp hir` / S-expression wire documents) and in-process
//! linked passes (owned [`HirArtifact`] values) both cross this boundary before reconstruction
//! into [`LoadedUnit`] or downstream dispatch.
//!
//! A well-formed S-expression or passing referential-integrity walk is never treated as proof of
//! semantic correctness. Every proposed replacement is checked fail-closed for:
//! - exact `SCHEMA_VERSION` and 64-bit `wire_shape_hash()`,
//! - full decode / `validate_hir_artifact` / external-definition integrity,
//! - span ordering (`start <= end`) and immutability across all units and carried providers,
//! - immutable `source_identity.relative_path` (passes cannot forge diagnostic file paths),
//! - unchanged type tables, interner, resolver, presentation, and retained proof/analysis tables,
//! - an explicitly admitted semantic delta rule (no pass-name allowlist), and
//! - live `loaded::reconstruct` acceptance before returning the validated result.

use std::error::Error;
use std::fmt;

use handroll::Sha256;
use radix_hir::HirId;
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, TypeId};

use crate::artifact::{HirArtifact, SCHEMA_VERSION};
use crate::error::HirArtifactError;
use crate::loaded::{LoadedUnit, reconstruct};
use crate::sexp::{decode_sexp, decode_sexp_with_external_defs, encode_sexp_compact};
use crate::shape::wire_shape_hash;
use crate::validate::{
    ExternalDefinitionMap, validate_hir_artifact, validate_hir_artifact_with_external_defs,
};

mod delta;
mod spans;
mod synthesis;

use delta::classify_hir_delta;
use spans::validate_all_spans;

const TRANSFORMED_HASH_DOMAIN_V1: &[u8] = b"faber.hir.pass_result.transformed.v1\0";

/// Optional pipeline stage context attached to pass-result validation failures.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassStageContext {
    /// Zero-based stage index in the pass pipeline, when known.
    pub stage_index: Option<usize>,
    /// Requested pass name at this stage, when known.
    pub requested_pass: Option<String>,
    /// Resolved provider label (executable path or in-process provider), when known.
    pub provider: Option<String>,
}

impl PassStageContext {
    /// Construct stage context from explicit optional fields.
    #[must_use]
    pub fn new(
        stage_index: Option<usize>,
        requested_pass: Option<String>,
        provider: Option<String>,
    ) -> Self {
        Self {
            stage_index,
            requested_pass,
            provider,
        }
    }

    /// Construct stage context for one concrete stage index, pass name, and provider label.
    #[must_use]
    pub fn for_stage(
        stage_index: usize,
        requested_pass: impl Into<String>,
        provider: impl Into<String>,
    ) -> Self {
        Self {
            stage_index: Some(stage_index),
            requested_pass: Some(requested_pass.into()),
            provider: Some(provider.into()),
        }
    }
}

/// Input representation accepted by the authoritative pass-result validator.
#[allow(clippy::large_enum_variant)]
pub enum PassResultInput<'a> {
    /// Raw `+++ sexp hir` unit document or standalone S-expression text.
    Sexp(&'a str),
    /// Owned in-memory [`HirArtifact`] produced by an in-process pass.
    Artifact(HirArtifact),
}

/// Record of one admitted scalar integer literal edit in an ordinary direct return.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarIntReturnLiteralEdit {
    /// Owning function definition identity.
    pub function: DefId,
    /// Edited return expression identity.
    pub expr_id: HirId,
    /// Declared scalar integer return type of the owning function.
    pub ty: TypeId,
    /// Canonical decimal spelling of the previous integer literal value.
    pub previous_value: String,
    /// Canonical decimal spelling of the validated replacement integer literal value.
    pub new_value: String,
    /// Preserved source span of the edited literal expression.
    pub span: Span,
}

/// Record of one admitted bounded synthesized private helper function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesizedPrivateHelper {
    /// Fresh module-local definition identity of the synthesized helper.
    pub def_id: DefId,
    /// Fresh HIR item identity of the synthesized helper.
    pub item_id: HirId,
    /// Appended interner symbol of the helper's unique name.
    pub name_symbol: Symbol,
    /// Exact name string of the synthesized helper.
    pub name: String,
    /// Existing scalar signed integer return type referenced in `previous.types`.
    pub ret_ty: TypeId,
    /// Canonical decimal spelling of the direct returned signed integer literal value.
    pub return_value: String,
    /// Source span of the synthesized item (derived from an existing declaration span in `previous`).
    pub span: Span,
}

/// Semantic change admitted by the pass-result validation policy.
///
/// New transformation rules extend this enum alongside an explicit verifier in the delta
/// classifier rather than trusting pass names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmittedPassDelta {
    /// No semantic change relative to the previous artifact.
    Identity,
    /// One or more type-preserving in-range integer literal edits in ordinary direct scalar returns.
    ScalarIntReturnLiteralEdits(Vec<ScalarIntReturnLiteralEdit>),
    /// One or more bounded synthesized private helper functions appended with coherent minimal metadata.
    SynthesizedPrivateHelpers(Vec<SynthesizedPrivateHelper>),
    /// Both scalar integer return literal edits and bounded synthesized private helper functions.
    Combined {
        /// Admitted scalar integer literal edits on pre-existing functions.
        literal_edits: Vec<ScalarIntReturnLiteralEdit>,
        /// Admitted bounded synthesized private helper functions appended to the module.
        synthesized_helpers: Vec<SynthesizedPrivateHelper>,
    },
}

/// Validated pass replacement paired with its reconstructed [`LoadedUnit`] and classified delta.
pub struct ValidatedPassResult {
    /// Validated artifact with original `source_identity.relative_path` preserved and a distinct
    /// transformed `source_identity.content_hash` assigned when content changed.
    pub artifact: HirArtifact,
    /// Live arenas and metadata reconstructed from `artifact`.
    pub loaded: LoadedUnit,
    /// Admitted semantic delta relative to the previous artifact.
    pub delta: AdmittedPassDelta,
}

impl fmt::Debug for ValidatedPassResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValidatedPassResult")
            .field("source_identity", &self.artifact.source_identity)
            .field("schema_version", &self.artifact.schema_version)
            .field("shape_hash", &self.artifact.shape_hash)
            .field("delta", &self.delta)
            .finish_non_exhaustive()
    }
}

/// Machine-readable classification of pass-result validation failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassResultErrorKind {
    /// Unit document framing failed (`+++ sexp hir` missing, empty, duplicated, or wrong tier).
    InvalidDocumentFraming,
    /// Schema version or 64-bit wire-shape hash differs from this build or the previous unit.
    IncompatibleSchemaOrShape,
    /// S-expression codec, referential-integrity, external-definition, or reconstruction failure.
    ArtifactIntegrity,
    /// Original source path was forged or content hash was mutated on an unchanged artifact.
    SourceIdentityViolation,
    /// A span has `start > end` or was mutated by the pass.
    SpanViolation,
    /// Type table, interner, resolver, presentation, or retained proof/analysis table was mutated.
    RetainedFactMutation,
    /// Integer literal edit falls outside the declared scalar integer type's exact range.
    IntegerLiteralOutOfRange,
    /// Integer literal edit targets a non-ordinary function or non-scalar-integer return type.
    IncompatibleReturnType,
    /// Integer literal edit targets an expression or function with dependent retained analysis facts.
    DependentFactInvalidated,
    /// Proposed semantic delta is not admitted by any owning validation rule.
    UnsupportedSemanticDelta,
}

/// Structured pass-result validation failure preserving original location and stage context.
#[derive(Debug)]
pub struct PassResultError {
    /// High-level failure category.
    pub kind: PassResultErrorKind,
    /// Specific delta or invariant tag naming the rejected change.
    pub delta_kind: &'static str,
    /// Original source path preserved from the previous artifact.
    pub source_path: String,
    /// Offending HIR span when available.
    pub span: Option<Span>,
    /// Optional pipeline stage context.
    pub stage: Option<PassStageContext>,
    /// Human-readable explanation of why the pass result was refused.
    pub detail: String,
    /// Underlying [`HirArtifactError`] when a codec, integrity, or reconstruction gate failed.
    pub artifact_error: Option<HirArtifactError>,
}

impl PassResultError {
    fn new(
        kind: PassResultErrorKind,
        delta_kind: &'static str,
        source_path: &str,
        span: Option<Span>,
        stage: Option<&PassStageContext>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            delta_kind,
            source_path: source_path.to_owned(),
            span,
            stage: stage.cloned(),
            detail: detail.into(),
            artifact_error: None,
        }
    }

    fn from_artifact_error(
        source_path: &str,
        stage: Option<&PassStageContext>,
        err: HirArtifactError,
    ) -> Self {
        let (kind, delta_kind) = match &err {
            HirArtifactError::UnsupportedSchemaVersion { .. } => (
                PassResultErrorKind::IncompatibleSchemaOrShape,
                "schema_version",
            ),
            HirArtifactError::UnsupportedWireShape { .. } => (
                PassResultErrorKind::IncompatibleSchemaOrShape,
                "wire_shape_hash",
            ),
            HirArtifactError::Malformed(_) => {
                (PassResultErrorKind::ArtifactIntegrity, "malformed_codec")
            }
            HirArtifactError::TruncatedArtifact => {
                (PassResultErrorKind::ArtifactIntegrity, "truncated_artifact")
            }
            HirArtifactError::DanglingIndex { .. } => {
                (PassResultErrorKind::ArtifactIntegrity, "dangling_index")
            }
            HirArtifactError::MalformedSnapshot { kind, detail }
                if *kind == "sexp" && detail == "reversed span" =>
            {
                (PassResultErrorKind::SpanViolation, "invalid_span")
            }
            HirArtifactError::MalformedSnapshot { .. } => {
                (PassResultErrorKind::ArtifactIntegrity, "malformed_snapshot")
            }
            HirArtifactError::InvalidPresentation { .. } => (
                PassResultErrorKind::ArtifactIntegrity,
                "invalid_presentation",
            ),
        };
        let detail = err.to_string();
        Self {
            kind,
            delta_kind,
            source_path: source_path.to_owned(),
            span: None,
            stage: stage.cloned(),
            detail,
            artifact_error: Some(err),
        }
    }
}

impl fmt::Display for PassResultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.source_path.is_empty() {
            write!(f, "<unknown-source>")?;
        } else {
            write!(f, "{}", self.source_path)?;
        }
        if let Some(span) = self.span {
            write!(f, ":{}..{}", span.start, span.end)?;
        }
        write!(f, ": ")?;
        if let Some(stage) = &self.stage {
            write!(f, "[")?;
            let mut wrote = false;
            if let Some(idx) = stage.stage_index {
                write!(f, "stage {idx}")?;
                wrote = true;
            }
            if let Some(pass) = &stage.requested_pass {
                if wrote {
                    write!(f, " ")?;
                }
                write!(f, "pass `{pass}`")?;
                wrote = true;
            }
            if let Some(provider) = &stage.provider {
                if wrote {
                    write!(f, " via ")?;
                }
                write!(f, "{provider}")?;
            }
            write!(f, "] ")?;
        }
        write!(
            f,
            "pass result rejected ({}): {}",
            self.delta_kind, self.detail
        )
    }
}

impl Error for PassResultError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.artifact_error
            .as_ref()
            .map(|err| err as &(dyn Error + 'static))
    }
}

/// Validate a proposed pass replacement (either S-expression text or an owned [`HirArtifact`])
/// against an immutable previous checked [`HirArtifact`].
///
/// Supports optional package-scoped [`ExternalDefinitionMap`] and optional [`PassStageContext`].
/// Refuses every unvalidated wire shape, integrity error, forged source path, invalid/mutated
/// span, mutated retained table, or unsupported semantic delta before reconstruction.
///
/// # Errors
///
/// Returns [`PassResultError`] preserving original `source_path`, offending `span` (when known),
/// and `stage` context on any validation, delta-admission, or reconstruction failure.
#[allow(clippy::result_large_err)]
pub fn validate_pass_result(
    previous: &HirArtifact,
    proposed: PassResultInput<'_>,
    external_defs: Option<&ExternalDefinitionMap>,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassResult, PassResultError> {
    match proposed {
        PassResultInput::Sexp(document) => {
            validate_pass_result_sexp(previous, document, external_defs, stage)
        }
        PassResultInput::Artifact(artifact) => {
            validate_pass_result_artifact(previous, artifact, external_defs, stage)
        }
    }
}

/// Validate a proposed `+++ sexp hir` / S-expression wire document against an immutable previous
/// checked [`HirArtifact`].
///
/// # Errors
///
/// Returns [`PassResultError`] on document-framing errors, decode/integrity errors, span or
/// source-identity violations, retained-table mutations, unsupported semantic deltas, or
/// reconstruction failure.
#[allow(clippy::result_large_err)]
pub fn validate_pass_result_sexp(
    previous: &HirArtifact,
    proposed_document: &str,
    external_defs: Option<&ExternalDefinitionMap>,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassResult, PassResultError> {
    let source_path = previous.source_identity.relative_path.as_str();
    validate_previous_header(previous, stage)?;
    let sexp_body = extract_hir_sexp_body(proposed_document, source_path, stage)?;
    let decoded = match external_defs {
        Some(defs) => decode_sexp_with_external_defs(&sexp_body, defs),
        None => decode_sexp(&sexp_body),
    }
    .map_err(|err| PassResultError::from_artifact_error(source_path, stage, err))?;
    validate_decoded_replacement(previous, decoded, stage)
}

/// Validate an owned [`HirArtifact`] returned by an in-process pass against an immutable previous
/// checked [`HirArtifact`].
///
/// # Errors
///
/// Returns [`PassResultError`] on schema/shape or referential-integrity errors, span or
/// source-identity violations, retained-table mutations, unsupported semantic deltas, or
/// reconstruction failure.
#[allow(clippy::result_large_err)]
pub fn validate_pass_result_artifact(
    previous: &HirArtifact,
    proposed: HirArtifact,
    external_defs: Option<&ExternalDefinitionMap>,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassResult, PassResultError> {
    let source_path = previous.source_identity.relative_path.as_str();
    validate_previous_header(previous, stage)?;
    match external_defs {
        Some(defs) => validate_hir_artifact_with_external_defs(&proposed, defs),
        None => validate_hir_artifact(&proposed),
    }
    .map_err(|err| PassResultError::from_artifact_error(source_path, stage, err))?;
    validate_decoded_replacement(previous, proposed, stage)
}

#[allow(clippy::result_large_err)]
fn validate_previous_header(
    previous: &HirArtifact,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let source_path = previous.source_identity.relative_path.as_str();
    if previous.schema_version != SCHEMA_VERSION {
        return Err(PassResultError::from_artifact_error(
            source_path,
            stage,
            HirArtifactError::UnsupportedSchemaVersion {
                found: previous.schema_version,
                expected: SCHEMA_VERSION,
            },
        ));
    }
    let expected_shape = wire_shape_hash();
    if previous.shape_hash != expected_shape {
        return Err(PassResultError::from_artifact_error(
            source_path,
            stage,
            HirArtifactError::UnsupportedWireShape {
                found: previous.shape_hash,
                expected: expected_shape,
            },
        ));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn extract_hir_sexp_body(
    document: &str,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<String, PassResultError> {
    let Some(first_non_empty) = document
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
    else {
        return Err(PassResultError::new(
            PassResultErrorKind::InvalidDocumentFraming,
            "empty_document",
            source_path,
            None,
            stage,
            "HIR pass output document is empty",
        ));
    };

    if !first_non_empty.starts_with("+++") {
        return Ok(document.to_owned());
    }

    let mut marker: Option<String> = None;
    let mut body = String::new();
    let mut hir_body: Option<String> = None;

    for line in document.lines() {
        let trimmed = line.trim_end();
        if trimmed.starts_with("+++") {
            if let Some(current) = marker.take() {
                finish_section(
                    &current,
                    std::mem::take(&mut body),
                    &mut hir_body,
                    source_path,
                    stage,
                )?;
            } else {
                body.clear();
            }
            marker = Some(trimmed.trim_start_matches("+++").trim().to_owned());
            continue;
        }
        if marker.is_some() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some(current) = marker {
        finish_section(&current, body, &mut hir_body, source_path, stage)?;
    }

    hir_body.ok_or_else(|| {
        PassResultError::new(
            PassResultErrorKind::InvalidDocumentFraming,
            "missing_hir_section",
            source_path,
            None,
            stage,
            "HIR pass document is missing required `+++ sexp hir` section",
        )
    })
}

#[allow(clippy::result_large_err)]
fn finish_section(
    marker: &str,
    body: String,
    hir_body: &mut Option<String>,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    if marker == "toml" {
        return Ok(());
    }
    if marker == "sexp hir"
        || marker
            .strip_prefix("sexp hir")
            .is_some_and(|rest| rest.starts_with(' '))
    {
        if hir_body.is_some() {
            return Err(PassResultError::new(
                PassResultErrorKind::InvalidDocumentFraming,
                "duplicate_hir_section",
                source_path,
                None,
                stage,
                "HIR pass document has duplicate `+++ sexp hir` sections",
            ));
        }
        if body.trim().is_empty() {
            return Err(PassResultError::new(
                PassResultErrorKind::InvalidDocumentFraming,
                "empty_hir_section",
                source_path,
                None,
                stage,
                "HIR pass document has an empty `+++ sexp hir` section",
            ));
        }
        *hir_body = Some(body);
        return Ok(());
    }
    Err(PassResultError::new(
        PassResultErrorKind::InvalidDocumentFraming,
        "unsupported_section",
        source_path,
        None,
        stage,
        format!(
            "HIR pass document contains unsupported section `+++ {marker}`; expected only `+++ sexp hir`"
        ),
    ))
}

#[allow(clippy::result_large_err)]
fn validate_decoded_replacement(
    previous: &HirArtifact,
    mut proposed: HirArtifact,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassResult, PassResultError> {
    let source_path = previous.source_identity.relative_path.as_str();

    // 1. Validate all spans (`start <= end`) before trusting or comparing anything further.
    validate_all_spans(&proposed, source_path, stage)?;

    // 2. Preserve original source path; passes may never forge `relative_path` or `portable_policy`.
    if proposed.source_identity.relative_path != previous.source_identity.relative_path {
        return Err(PassResultError::new(
            PassResultErrorKind::SourceIdentityViolation,
            "forged_source_path",
            source_path,
            None,
            stage,
            format!(
                "pass altered source_identity.relative_path from `{}` to `{}`",
                previous.source_identity.relative_path, proposed.source_identity.relative_path
            ),
        ));
    }
    if proposed.portable_policy != previous.portable_policy {
        return Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            "mutated_portable_policy",
            source_path,
            None,
            stage,
            "pass altered portable_policy metadata",
        ));
    }

    // 3. Enforce immutability of type/symbol arenas, presentation, and retained proof/analysis tables.
    //    `kernel_eligibility` is checked after structural item-count classification so adding/removing
    //    a function reports `added_or_removed_item` rather than its accompanying eligibility row.
    //    When items are appended, `interner` prefix, `function_facts`, `callable_discipline`, and
    //    `kernel_eligibility` are checked under the bounded synthesized-helper rules.
    check_retained_tables_before_delta(previous, &proposed, source_path, stage)?;
    if proposed.hir.items.len() <= previous.hir.items.len() {
        check_conditional_retained_tables_unchanged(previous, &proposed, source_path, stage)?;
    } else {
        synthesis::check_interner_append_only_prefix(previous, &proposed, source_path, stage)?;
        if proposed.function_facts.entry != previous.function_facts.entry {
            return Err(PassResultError::new(
                PassResultErrorKind::RetainedFactMutation,
                "mutated_function_facts",
                source_path,
                None,
                stage,
                "pass mutated function_facts entry metadata",
            ));
        }
    }

    // 4. Classify and validate the semantic delta against the admitted delta policy.
    let delta = classify_hir_delta(previous, &proposed, stage)?;

    match &delta {
        AdmittedPassDelta::Identity | AdmittedPassDelta::ScalarIntReturnLiteralEdits(_) => {
            if proposed.kernel_eligibility != previous.kernel_eligibility {
                return Err(PassResultError::new(
                    PassResultErrorKind::RetainedFactMutation,
                    "mutated_kernel_eligibility",
                    source_path,
                    None,
                    stage,
                    "pass mutated kernel_eligibility table",
                ));
            }
        }
        AdmittedPassDelta::SynthesizedPrivateHelpers(helpers)
        | AdmittedPassDelta::Combined {
            synthesized_helpers: helpers,
            ..
        } => {
            synthesis::validate_synthesized_kernel_eligibility(
                previous,
                &proposed,
                helpers,
                source_path,
                stage,
            )?;
        }
    }

    // 5. Assign normalized source identity: preserve original `relative_path`; for `Identity` require
    //    unchanged `content_hash`, and for transformed results assign a distinct deterministic SHA-256.
    match &delta {
        AdmittedPassDelta::Identity => {
            if proposed.source_identity.content_hash != previous.source_identity.content_hash {
                return Err(PassResultError::new(
                    PassResultErrorKind::SourceIdentityViolation,
                    "forged_content_hash",
                    source_path,
                    None,
                    stage,
                    "identity pass mutated source_identity.content_hash without transforming HIR",
                ));
            }
        }
        AdmittedPassDelta::ScalarIntReturnLiteralEdits(_)
        | AdmittedPassDelta::SynthesizedPrivateHelpers(_)
        | AdmittedPassDelta::Combined { .. } => {
            proposed
                .source_identity
                .relative_path
                .clone_from(&previous.source_identity.relative_path);
            proposed.source_identity.content_hash =
                compute_transformed_content_hash(previous, &mut proposed, source_path, stage)?;
        }
    }

    // 6. Prove live reconstruction succeeds before returning the validated artifact.
    let loaded = reconstruct(proposed.clone())
        .map_err(|err| PassResultError::from_artifact_error(source_path, stage, err))?;

    Ok(ValidatedPassResult {
        artifact: proposed,
        loaded,
        delta,
    })
}

#[allow(clippy::result_large_err)]
fn compute_transformed_content_hash(
    previous: &HirArtifact,
    proposed: &mut HirArtifact,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<String, PassResultError> {
    let saved = std::mem::take(&mut proposed.source_identity.content_hash);
    let encoded = encode_sexp_compact(proposed)
        .map_err(|err| PassResultError::from_artifact_error(source_path, stage, err));
    proposed.source_identity.content_hash = saved;
    let canonical_sexp = encoded?;

    let mut hasher = Sha256::new();
    hasher.update(TRANSFORMED_HASH_DOMAIN_V1);
    hasher.update(previous.source_identity.content_hash.as_bytes());
    hasher.update(b"\0");
    hasher.update(canonical_sexp.as_bytes());
    let mut digest = hasher.finalize_hex();
    if digest == previous.source_identity.content_hash {
        let mut rehash = Sha256::new();
        rehash.update(TRANSFORMED_HASH_DOMAIN_V1);
        rehash.update(b"distinct\0");
        rehash.update(digest.as_bytes());
        digest = rehash.finalize_hex();
    }
    Ok(digest)
}

#[allow(clippy::result_large_err)]
fn check_retained_tables_before_delta(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let reject = |delta_kind: &'static str, span: Option<Span>, detail: &str| {
        Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            delta_kind,
            source_path,
            span,
            stage,
            detail.to_owned(),
        ))
    };

    if proposed.types != previous.types {
        return reject("mutated_types", None, "pass mutated type/index snapshot");
    }
    if proposed.authored_wide_int != previous.authored_wide_int {
        return reject(
            "mutated_authored_wide_int",
            None,
            "pass mutated authored_wide_int provenance",
        );
    }
    if proposed.resolved_generic_calls != previous.resolved_generic_calls {
        let span = proposed
            .resolved_generic_calls
            .iter()
            .zip(&previous.resolved_generic_calls)
            .find(|(a, b)| a != b)
            .map(|(a, _)| a.call_span);
        return reject(
            "mutated_resolved_generic_calls",
            span,
            "pass mutated resolved_generic_calls table",
        );
    }
    if proposed.conversion_policy_verdicts != previous.conversion_policy_verdicts {
        return reject(
            "mutated_conversion_policy_verdicts",
            None,
            "pass mutated conversion_policy_verdicts table",
        );
    }
    if proposed.radix_lanes != previous.radix_lanes {
        return reject(
            "mutated_radix_lanes",
            None,
            "pass mutated radix_lanes table",
        );
    }
    if proposed.resolver != previous.resolver {
        return reject("mutated_resolver", None, "pass mutated resolver snapshot");
    }
    if proposed.libraries != previous.libraries {
        return reject("mutated_libraries", None, "pass mutated libraries registry");
    }
    if proposed.resolved_uses != previous.resolved_uses {
        return reject(
            "mutated_resolved_uses",
            None,
            "pass mutated resolved_uses table",
        );
    }
    if proposed.analysis_stamp != previous.analysis_stamp {
        return reject(
            "mutated_analysis_stamp",
            None,
            "pass mutated analysis_stamp",
        );
    }
    if proposed.gpu_builtins != previous.gpu_builtins {
        return reject(
            "mutated_gpu_builtins",
            None,
            "pass mutated gpu_builtins table",
        );
    }
    if proposed.capability_provenance != previous.capability_provenance {
        return reject(
            "mutated_provenance",
            None,
            "pass mutated capability_provenance table",
        );
    }
    if proposed.provider_units != previous.provider_units {
        return reject("mutated_providers", None, "pass mutated provider_units");
    }
    if proposed.local_constant_facts != previous.local_constant_facts {
        return reject(
            "mutated_local_constant_facts",
            None,
            "pass mutated local_constant_facts table",
        );
    }
    if proposed.shape_obligations != previous.shape_obligations {
        return reject(
            "mutated_shape_obligations",
            None,
            "pass mutated shape_obligations table",
        );
    }
    if proposed.contract_roles != previous.contract_roles {
        return reject(
            "mutated_contract_roles",
            None,
            "pass mutated contract_roles table",
        );
    }
    if proposed.kernel_requirements != previous.kernel_requirements {
        return reject(
            "mutated_kernel_requirements",
            None,
            "pass mutated kernel_requirements table",
        );
    }
    if proposed.tensor_edge_policies != previous.tensor_edge_policies {
        return reject(
            "mutated_tensor_edge_policies",
            None,
            "pass mutated tensor_edge_policies table",
        );
    }
    if proposed.display_tokens != previous.display_tokens {
        return reject(
            "mutated_display_tokens",
            None,
            "pass mutated display_tokens",
        );
    }
    if proposed.conversation_constructor != previous.conversation_constructor {
        return reject(
            "mutated_conversation_constructor",
            None,
            "pass mutated conversation_constructor",
        );
    }
    if proposed.discard_binding_exprs != previous.discard_binding_exprs {
        return reject(
            "mutated_discard_exprs",
            None,
            "pass mutated discard_binding_exprs table",
        );
    }
    if proposed.deprecations != previous.deprecations {
        return reject(
            "mutated_deprecations",
            None,
            "pass mutated deprecations table",
        );
    }
    if proposed.cli_program != previous.cli_program {
        return reject("mutated_cli_program", None, "pass mutated cli_program");
    }
    if proposed.presentation != previous.presentation {
        return reject(
            "mutated_presentation",
            None,
            "pass mutated presentation sidecar",
        );
    }

    Ok(())
}

#[allow(clippy::result_large_err)]
fn check_conditional_retained_tables_unchanged(
    previous: &HirArtifact,
    proposed: &HirArtifact,
    source_path: &str,
    stage: Option<&PassStageContext>,
) -> Result<(), PassResultError> {
    let reject = |delta_kind: &'static str, detail: &str| {
        Err(PassResultError::new(
            PassResultErrorKind::RetainedFactMutation,
            delta_kind,
            source_path,
            None,
            stage,
            detail.to_owned(),
        ))
    };

    if proposed.interner != previous.interner {
        return reject("mutated_interner", "pass mutated symbol interner table");
    }
    if proposed.function_facts != previous.function_facts {
        return reject(
            "mutated_function_facts",
            "pass mutated function_facts table",
        );
    }
    if proposed.callable_discipline != previous.callable_discipline {
        return reject(
            "mutated_callable_discipline",
            "pass mutated callable_discipline table",
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "pass_result_test.rs"]
mod tests;

#[cfg(test)]
#[path = "pass_synthesis_test.rs"]
mod pass_synthesis_test;
