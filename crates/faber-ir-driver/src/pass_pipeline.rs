//! Ordered single-unit HIR pass pipeline executor over checked [`HirArtifact`] values.
//!
//! Composes zero or more HIR pass stages in exact [`PassPlan::stages`] order
//! without re-entering source parsing, typechecking, or target emission between
//! stages. Every stage candidate crosses the authoritative C1 validation
//! boundary ([`radix_hir_fhir::pass_result`]) before advancing to the next
//! stage or reconstructing the final [`LoadedUnit`].
//!
//! Key invariants:
//! - Caller-owned [`HirArtifact`] inputs are immutable and never mutated on success or failure.
//! - Package-mode [`PassPlan`] values are explicitly rejected by this single-unit executor.
//! - Empty plans short-circuit cleanly with an exact clone of the input, zero adapter calls,
//!   and `loaded: None`.
//! - Stages execute strictly in planned order without deduplication or reordering.
//! - Any adapter or C1 validation failure halts immediately before subsequent stages execute
//!   and preserves 0-based `stage_index`, 1-based stage display, requested name, provider
//!   identity, originating `source_path`, and offending [`Span`] when available.

use std::error::Error;
use std::fmt;

use faber_cli::exit_status;
use radix::module::lexer::Span;
use radix_hir_fhir::pass_result::{validate_pass_result_artifact, validate_pass_result_sexp};

pub use faber_cli::emitter_protocol::{
    Failure, PassProviderIdentity, PassStageFailure, PassStageFailureKind,
};
pub use radix_hir_fhir::loaded::LoadedUnit;
pub use radix_hir_fhir::{
    AdmittedPassDelta, HirArtifact, PassResultError, PassResultErrorKind, PassStageContext,
    ScalarIntReturnLiteralEdit,
};

pub use super::linked_pass::{
    DispatchingPackagePassAdapter, DispatchingUnitPassAdapter, LinkedPackagePassAdapter,
    PackagePassPipelineError, PackagePassPipelineErrorKind, PackagePassPipelineOutput,
    PackagePassStageAdapter, PackageStageCandidate, PackageStageExecutionRecord,
    PassTransportCounters, SealedHirPackage, execute_package_pass_pipeline,
    execute_package_pass_pipeline_tracked, execute_package_pass_pipeline_with,
};
pub use super::pass_plan::{PassPlan, PlannedPassStage, ResolvedPassProvider};
pub use super::pass_process::{PassProcessError, PassProcessErrorKind, TransformLimits};

/// Candidate output returned by one [`UnitPassStageAdapter`] stage invocation.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum StageCandidate {
    /// Stage left the input HIR unchanged (`AdmittedPassDelta::Identity`) without S-exp encoding.
    Unchanged,
    /// Stage returned an owned candidate [`HirArtifact`] for in-memory C1 validation.
    Artifact(HirArtifact),
    /// Stage returned a framed `+++ sexp hir` or raw S-expression document for C1 decoding and validation.
    Document(String),
}

/// Typed stage adapter invoked once per ordered stage occurrence in a single-unit [`PassPlan`].
///
/// Shared by [`ExternalUnitPassAdapter`], linked in-process pass runners, and test spies.
pub trait UnitPassStageAdapter {
    /// Execute one planned HIR pass stage against an immutable checked [`HirArtifact`].
    ///
    /// # Errors
    ///
    /// Returns [`PassProcessError`] when the stage fails to run, times out, refuses, or
    /// returns malformed transport output.
    fn execute_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &HirArtifact,
    ) -> Result<StageCandidate, PassProcessError>;
}

/// Default [`UnitPassStageAdapter`] delegating stage execution to
/// [`super::pass_process::transform_planned_stage_artifact`].
#[derive(Clone, Debug, Default)]
pub struct ExternalUnitPassAdapter {
    limits: TransformLimits,
}

impl ExternalUnitPassAdapter {
    /// Construct a new adapter applying `limits` to every stage invocation.
    #[must_use]
    pub fn new(limits: TransformLimits) -> Self {
        Self { limits }
    }

    /// Bounded I/O and timeout limits applied to each stage invocation.
    #[must_use]
    pub fn limits(&self) -> TransformLimits {
        self.limits
    }
}

impl UnitPassStageAdapter for ExternalUnitPassAdapter {
    fn execute_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &HirArtifact,
    ) -> Result<StageCandidate, PassProcessError> {
        let candidate = super::pass_process::transform_planned_stage_artifact(
            stage,
            provider,
            None,
            input,
            self.limits,
        )?;
        if candidate.unchanged {
            Ok(StageCandidate::Unchanged)
        } else {
            Ok(StageCandidate::Artifact(candidate.artifact))
        }
    }
}

/// Provenance and admitted semantic delta recorded for one executed stage occurrence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageExecutionRecord {
    /// Zero-based stage index in [`PassPlan::stages`].
    pub stage_index: usize,
    /// Exact pass name requested at this stage.
    pub requested_name: String,
    /// Resolved pass provider identity that executed this stage.
    pub provider: PassProviderIdentity,
    /// `source_identity.content_hash` of the input artifact supplied to this stage.
    pub input_content_hash: String,
    /// `source_identity.content_hash` of the C1-validated artifact produced by this stage.
    pub output_content_hash: String,
    /// Admitted semantic delta classified by C1 validation.
    pub delta: AdmittedPassDelta,
}

/// Output of an ordered single-unit HIR pass pipeline execution.
pub struct PassPipelineOutput {
    /// Final checked HIR artifact (exact clone of caller input when `plan.is_empty()`).
    pub artifact: HirArtifact,
    /// Reconstructed [`LoadedUnit`] from the final C1 validation, or `None` when zero stages ran.
    pub loaded: Option<LoadedUnit>,
    /// Ordered execution records matching [`PassPlan::stages`] one-for-one.
    pub stages: Vec<StageExecutionRecord>,
    /// Initial `source_identity.content_hash` before stage 0.
    pub initial_content_hash: String,
    /// Final `source_identity.content_hash` after the last stage (or `initial_content_hash` if empty).
    pub final_content_hash: String,
    /// Originating `source_identity.relative_path` preserved across all stages.
    pub source_path: String,
}

impl fmt::Debug for PassPipelineOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PassPipelineOutput")
            .field("source_path", &self.source_path)
            .field("initial_content_hash", &self.initial_content_hash)
            .field("final_content_hash", &self.final_content_hash)
            .field("stages", &self.stages)
            .field("has_loaded", &self.loaded.is_some())
            .finish_non_exhaustive()
    }
}

/// Failure category returned by [`execute_unit_pass_pipeline`] and
/// [`execute_unit_pass_pipeline_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassPipelineErrorKind {
    /// Single-unit executor was given a package-mode [`PassPlan`].
    PackagePlanUnsupported,
    /// Planned stage referenced a missing provider entry in [`PassPlan`].
    InvalidPlan,
    /// Stage adapter failed while executing a stage.
    StageExecution,
    /// C1 validation rejected the candidate output before advancing to the next stage.
    ValidationRejected,
}

/// Stage-attributed error returned when single-unit HIR pass pipeline execution fails.
#[derive(Debug)]
pub struct PassPipelineError {
    /// Failure category.
    pub kind: PassPipelineErrorKind,
    /// Zero-based stage index where failure occurred, when tied to a stage.
    pub stage_index: Option<usize>,
    /// Exact pass name requested at the failing stage, when tied to a stage.
    pub requested_name: Option<String>,
    /// Selected provider identity at the failing stage, when tied to a stage.
    pub provider: Option<PassProviderIdentity>,
    /// Originating source path preserved from the checked unit or C1 [`PassResultError`].
    pub source_path: String,
    /// Offending source span preserved from C1 [`PassResultError`], when available.
    pub span: Option<Span>,
    /// Underlying stage execution error when `kind` is [`PassPipelineErrorKind::StageExecution`].
    pub process_error: Option<Box<PassProcessError>>,
    /// Underlying C1 validation error when `kind` is [`PassPipelineErrorKind::ValidationRejected`].
    pub validation_error: Option<Box<PassResultError>>,
    /// Concise failure explanation without raw HIR or source bodies.
    pub reason: String,
    /// Protocol `sysexits.h`-style exit status class (`exit_status::*`).
    pub status: i32,
}

impl PassPipelineError {
    fn package_plan_unsupported(source_path: &str) -> Self {
        Self {
            kind: PassPipelineErrorKind::PackagePlanUnsupported,
            stage_index: None,
            requested_name: None,
            provider: None,
            source_path: source_path.to_owned(),
            span: None,
            process_error: None,
            validation_error: None,
            reason: "single-unit HIR pass executor cannot execute a package-mode pass plan"
                .to_owned(),
            status: exit_status::UNAVAILABLE,
        }
    }

    fn missing_provider(stage: &PlannedPassStage, source_path: &str) -> Self {
        Self {
            kind: PassPipelineErrorKind::InvalidPlan,
            stage_index: Some(stage.stage_index),
            requested_name: Some(stage.requested_name.clone()),
            provider: None,
            source_path: source_path.to_owned(),
            span: None,
            process_error: None,
            validation_error: None,
            reason: format!(
                "pass plan missing provider index {} for stage `{}`",
                stage.provider_index, stage.requested_name
            ),
            status: exit_status::SOFTWARE,
        }
    }

    fn from_process_error(source_path: &str, err: PassProcessError) -> Self {
        let stage_index = Some(err.stage_index);
        let requested_name = Some(err.requested_pass.clone());
        let provider = Some(err.provider.clone());
        let reason = err.reason.clone();
        let status = err.status;
        Self {
            kind: PassPipelineErrorKind::StageExecution,
            stage_index,
            requested_name,
            provider,
            source_path: source_path.to_owned(),
            span: None,
            process_error: Some(Box::new(err)),
            validation_error: None,
            reason,
            status,
        }
    }

    fn from_validation_error(
        stage: &PlannedPassStage,
        provider: &PassProviderIdentity,
        err: PassResultError,
    ) -> Self {
        let status = match err.kind {
            PassResultErrorKind::IncompatibleSchemaOrShape => exit_status::CONFIG,
            PassResultErrorKind::InvalidDocumentFraming
            | PassResultErrorKind::ArtifactIntegrity
            | PassResultErrorKind::SourceIdentityViolation
            | PassResultErrorKind::SpanViolation
            | PassResultErrorKind::RetainedFactMutation
            | PassResultErrorKind::IntegerLiteralOutOfRange
            | PassResultErrorKind::IncompatibleReturnType
            | PassResultErrorKind::DependentFactInvalidated
            | PassResultErrorKind::UnsupportedSemanticDelta => exit_status::DATA_ERROR,
        };
        let source_path = err.source_path.clone();
        let span = err.span;
        let reason = format!("{}: {}", err.delta_kind, err.detail);
        Self {
            kind: PassPipelineErrorKind::ValidationRejected,
            stage_index: Some(stage.stage_index),
            requested_name: Some(stage.requested_name.clone()),
            provider: Some(provider.clone()),
            source_path,
            span,
            process_error: None,
            validation_error: Some(Box::new(err)),
            reason,
            status,
        }
    }

    /// One-based stage number (`stage_index + 1`) for human-facing diagnostics.
    #[must_use]
    pub fn stage_display(&self) -> Option<usize> {
        self.stage_index.map(|idx| idx.saturating_add(1))
    }

    /// Convert this pipeline failure into the shared protocol [`Failure`].
    #[must_use]
    pub fn to_failure(&self) -> Failure {
        if let Some(proc_err) = &self.process_error
            && !proc_err.refusals.is_empty()
        {
            return proc_err.to_failure();
        }
        Failure::new(self.status, self.to_string())
    }
}

impl fmt::Display for PassPipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let (Some(one_based), Some(requested_name)) =
            (self.stage_display(), &self.requested_name)
        {
            write!(f, "pass #{one_based} (`{requested_name}`")?;
            if let Some(provider) = &self.provider {
                write!(f, " via {provider}")?;
            }
            write!(f, ")")?;
        } else {
            write!(f, "pass pipeline")?;
        }

        if !self.source_path.is_empty() {
            write!(f, " at {}", self.source_path)?;
            if let Some(span) = self.span {
                write!(f, ":{}..{}", span.start, span.end)?;
            }
        } else if let Some(span) = self.span {
            write!(f, " at {}..{}", span.start, span.end)?;
        }

        write!(f, ": {}", self.reason)?;

        if let Some(proc_err) = &self.process_error
            && let (Some(expected), Some(actual)) =
                (&proc_err.expected_contract, &proc_err.actual_contract)
        {
            write!(f, " (expected {expected}, got {actual})")?;
        }
        Ok(())
    }
}

impl Error for PassPipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        if let Some(err) = &self.validation_error {
            return Some(err.as_ref());
        }
        if let Some(err) = &self.process_error {
            return Some(err.as_ref());
        }
        None
    }
}

/// Execute an ordered single-unit HIR pass pipeline over an immutable checked
/// [`HirArtifact`] using [`DispatchingUnitPassAdapter`].
///
/// Routes linked passes (`supports_sealed_ir() == true`) directly in-process via
/// `PassInput::SealedIr` with zero S-expression serialization, while external
/// executables and text-only passes run through `pass_process`.
///
/// # Errors
///
/// Returns [`PassPipelineError`] if `plan` is a package plan, or if any stage fails
/// execution or C1 validation. Subsequent stages are never invoked after an error.
#[allow(clippy::result_large_err)]
pub fn execute_unit_pass_pipeline(
    plan: &PassPlan,
    initial: &HirArtifact,
    limits: TransformLimits,
) -> Result<PassPipelineOutput, PassPipelineError> {
    let mut adapter = DispatchingUnitPassAdapter::new(limits);
    execute_unit_pass_pipeline_with(plan, initial, &mut adapter)
}

/// Execute an ordered single-unit HIR pass pipeline via [`DispatchingUnitPassAdapter`]
/// and return both the pipeline output and transport instrumentation counters.
///
/// # Errors
///
/// Returns [`PassPipelineError`] if `plan` is a package plan, or if any stage fails
/// execution or C1 validation. Subsequent stages are never invoked after an error.
#[allow(clippy::result_large_err)]
pub fn execute_unit_pass_pipeline_tracked(
    plan: &PassPlan,
    initial: &HirArtifact,
    limits: TransformLimits,
) -> Result<(PassPipelineOutput, PassTransportCounters), PassPipelineError> {
    let mut adapter = DispatchingUnitPassAdapter::new(limits);
    let output = execute_unit_pass_pipeline_with(plan, initial, &mut adapter)?;
    Ok((output, adapter.counters()))
}

/// Execute an ordered single-unit HIR pass pipeline over an immutable checked
/// [`HirArtifact`] using a caller-supplied [`UnitPassStageAdapter`].
///
/// Never mutates `initial`. Runs each stage occurrence in exact [`PassPlan::stages`]
/// order (including duplicate pass names) and validates every stage output with C1
/// before advancing.
///
/// # Errors
///
/// Returns [`PassPipelineError`] if `plan` is a package plan, if a stage references an
/// invalid provider index, or if any stage fails execution or C1 validation.
#[allow(clippy::result_large_err)]
pub fn execute_unit_pass_pipeline_with<A: UnitPassStageAdapter + ?Sized>(
    plan: &PassPlan,
    initial: &HirArtifact,
    adapter: &mut A,
) -> Result<PassPipelineOutput, PassPipelineError> {
    if plan.package() {
        return Err(PassPipelineError::package_plan_unsupported(
            &initial.source_identity.relative_path,
        ));
    }

    let initial_content_hash = initial.source_identity.content_hash.clone();
    let source_path = initial.source_identity.relative_path.clone();

    if plan.is_empty() {
        return Ok(PassPipelineOutput {
            artifact: initial.clone(),
            loaded: None,
            stages: Vec::new(),
            initial_content_hash: initial_content_hash.clone(),
            final_content_hash: initial_content_hash,
            source_path,
        });
    }

    let mut current = initial.clone();
    let mut final_loaded: Option<LoadedUnit> = None;
    let mut stages = Vec::with_capacity(plan.len());

    for stage in plan.stages() {
        let Some(provider) = plan.provider(stage) else {
            return Err(PassPipelineError::missing_provider(
                stage,
                &current.source_identity.relative_path,
            ));
        };

        let input_content_hash = current.source_identity.content_hash.clone();
        let candidate = adapter
            .execute_stage(stage, provider, &current)
            .map_err(|err| {
                PassPipelineError::from_process_error(&current.source_identity.relative_path, err)
            })?;

        let stage_ctx = PassStageContext::for_stage(
            stage.stage_index,
            &stage.requested_name,
            provider.identity.to_string(),
        );
        let validated = match candidate {
            StageCandidate::Unchanged => {
                validate_pass_result_artifact(&current, current.clone(), None, Some(&stage_ctx))
            }
            StageCandidate::Artifact(artifact) => {
                validate_pass_result_artifact(&current, artifact, None, Some(&stage_ctx))
            }
            StageCandidate::Document(document) => {
                validate_pass_result_sexp(&current, &document, None, Some(&stage_ctx))
            }
        }
        .map_err(|err| PassPipelineError::from_validation_error(stage, &provider.identity, err))?;

        let output_content_hash = validated.artifact.source_identity.content_hash.clone();
        stages.push(StageExecutionRecord {
            stage_index: stage.stage_index,
            requested_name: stage.requested_name.clone(),
            provider: provider.identity.clone(),
            input_content_hash,
            output_content_hash,
            delta: validated.delta,
        });

        current = validated.artifact;
        final_loaded = Some(validated.loaded);
    }

    let final_content_hash = current.source_identity.content_hash.clone();

    Ok(PassPipelineOutput {
        artifact: current,
        loaded: final_loaded,
        stages,
        initial_content_hash,
        final_content_hash,
        source_path,
    })
}

#[cfg(test)]
#[path = "pass_pipeline_test.rs"]
mod tests;
