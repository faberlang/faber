//! Linked in-process HIR pass dispatch over compiler-owned single-unit and
//! package HIR without S-expression text round-tripping.
//!
//! Composes linked [`InProcessPass`] providers and external pass executables in
//! any order through [`DispatchingUnitPassAdapter`] (unit mode) and routes linked
//! multi-module package passes through [`LinkedPackagePassAdapter`] and D1
//! ([`radix_hir_fhir::pass_package`]).
//!
//! Key invariants:
//! - Compiler-owned sealed IR payloads (`HirArtifact`, `SealedHirPackage`) stay
//!   strictly inside `faber-ir-driver`; `faber-emitter-api` remains 100% free of
//!   compiler dependencies.
//! - Eligible linked passes (`supports_sealed_ir() == true`) receive
//!   [`PassInput::SealedIr`] with zero S-expression encodes or decodes.
//! - External passes (and linked passes without `supports_sealed_ir()`) serialize
//!   to `+++ sexp hir` strictly at the process/text boundary.
//! - Every `PassOutput::SealedIr` replacement is downcast through one centralized
//!   fail-closed check before C1 or D1 validation or any downstream stage runs.

use std::any::Any;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

use faber_cli::emitter_protocol::faber_emitter_api::{
    InProcessPass, PassOptions, PassOutput, PassRequest,
};
use faber_cli::emitter_protocol::{Failure, PassProviderIdentity, in_process_pass};
use faber_cli::exit_status;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::LoadedUnit;
use radix_hir_fhir::pass_package::{
    PackagePassDelta, PassPackageError, ValidatedPassPackage, validate_pass_package_artifacts,
};
use radix_hir_fhir::pass_result::{PassResultErrorKind, PassStageContext};
use radix_hir_fhir::{ExternalDefinitionMap, HirArtifact};

use super::pass_package_transport::{
    PackageTransformLimits, PassPackageTransportError, PassPackageTransportErrorKind,
    transform_planned_package_stage,
};
use super::pass_pipeline::{StageCandidate, UnitPassStageAdapter};
use super::pass_plan::{PassPlan, PlannedPassStage, ResolvedPassProvider};
use super::pass_process::{
    PassProcessError, PassProcessErrorKind, StageTarget, TransformLimits,
    encode_hir_unit_document_for_stage, invoke_in_process_pass_guarded,
    missing_in_process_pass_error, run_external_transform, run_in_process_document_transform,
};

/// Compiler-owned `'static` package payload passed via [`PassInput::SealedIr`]
/// and returned via [`PassOutput::SealedIr`] for zero-serialization package
/// passes.
#[derive(Clone, Debug, PartialEq)]
pub struct SealedHirPackage {
    /// Package transport envelope (`EmitterPackage` v1).
    pub package: EmitterPackage,
    /// Checked per-module [`HirArtifact`] units aligned one-to-one with `package.modules`.
    pub artifacts: Vec<HirArtifact>,
}

/// Deterministic transport instrumentation counters across HIR pass execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassTransportCounters {
    /// Number of HIR units encoded into `+++ sexp hir` text at a process/text boundary.
    pub sexp_encodes: u64,
    /// Number of HIR units decoded from `+++ sexp hir` text at a process/text boundary.
    pub sexp_decodes: u64,
    /// Number of stage invocations dispatched to a linked pass via `PassInput::SealedIr`.
    pub linked_sealed_calls: u64,
    /// Number of stage invocations dispatched to a linked pass via `PassInput::Document`.
    pub linked_document_calls: u64,
    /// Number of stage invocations dispatched to an external pass executable.
    pub external_process_calls: u64,
}

fn downcast_sealed_output<T: 'static>(
    target: StageTarget<'_>,
    payload: Box<dyn Any + Send>,
    expected_type: &str,
) -> Result<Box<T>, PassProcessError> {
    payload.downcast::<T>().map_err(|_wrong| PassProcessError {
        stage_index: target.stage_index,
        requested_pass: target.requested_pass.to_owned(),
        provider: target.provider.clone(),
        kind: PassProcessErrorKind::InvalidOutput,
        expected_contract: Some(format!("sealed IR payload `{expected_type}`")),
        actual_contract: Some("mismatched `PassOutput::SealedIr` concrete type".to_owned()),
        reason: format!(
            "in-process pass `{}` returned `PassOutput::SealedIr` with wrong concrete type (expected `{expected_type}`)",
            target.provider.name
        ),
        refusals: Vec::new(),
        stderr_lines: Vec::new(),
        status: exit_status::DATA_ERROR,
    })
}

fn unexpected_sealed_output_error(
    target: StageTarget<'_>,
    expected_type: &str,
    actual_variant: &str,
) -> PassProcessError {
    PassProcessError {
        stage_index: target.stage_index,
        requested_pass: target.requested_pass.to_owned(),
        provider: target.provider.clone(),
        kind: PassProcessErrorKind::InvalidOutput,
        expected_contract: Some(format!(
            "`PassOutput::Unchanged` or `PassOutput::SealedIr({expected_type})`"
        )),
        actual_contract: Some(actual_variant.to_owned()),
        reason: format!(
            "in-process pass `{}` returned {actual_variant} for a `SealedIr` request",
            target.provider.name
        ),
        refusals: Vec::new(),
        stderr_lines: Vec::new(),
        status: exit_status::DATA_ERROR,
    }
}

fn execute_linked_sealed_unit_stage(
    target: StageTarget<'_>,
    pass: &dyn InProcessPass,
    input: &HirArtifact,
    options: &PassOptions,
    limits: TransformLimits,
    counters: &mut PassTransportCounters,
) -> Result<StageCandidate, PassProcessError> {
    counters.linked_sealed_calls += 1;
    let request = PassRequest::sealed_ir(input).with_options(options.clone());
    let output = invoke_in_process_pass_guarded(
        target,
        pass,
        request,
        "`PassOutput::Unchanged` or `PassOutput::SealedIr(HirArtifact)`",
        limits,
    )?;

    match output {
        PassOutput::Unchanged => Ok(StageCandidate::Unchanged),
        PassOutput::SealedIr(boxed) => {
            let replacement = downcast_sealed_output::<HirArtifact>(target, boxed, "HirArtifact")?;
            Ok(StageCandidate::Artifact(*replacement))
        }
        PassOutput::Document(_) => Err(unexpected_sealed_output_error(
            target,
            "HirArtifact",
            "`PassOutput::Document`",
        )),
        PassOutput::PackageWritten => Err(unexpected_sealed_output_error(
            target,
            "HirArtifact",
            "`PassOutput::PackageWritten`",
        )),
    }
}

/// Invoke one linked [`InProcessPass`] over a single-unit [`HirArtifact`].
///
/// Uses [`PassInput::SealedIr`] with zero S-expression encode/decode calls when
/// `pass.supports_sealed_ir()` is `true`, and falls back to `+++ sexp hir`
/// document transport otherwise.
///
/// # Errors
///
/// Returns [`PassProcessError`] if the linked pass is not registered, panics,
/// returns an error/refusal, returns an unexpected output variant, or returns a
/// mismatched `SealedIr` concrete payload type.
pub fn execute_linked_unit_stage(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    input: &HirArtifact,
    options: &PassOptions,
    limits: TransformLimits,
    counters: &mut PassTransportCounters,
) -> Result<StageCandidate, PassProcessError> {
    let target = StageTarget {
        stage_index,
        requested_pass,
        provider,
    };
    let Some(pass) = in_process_pass(&provider.path) else {
        return Err(missing_in_process_pass_error(target));
    };

    if pass.supports_sealed_ir() {
        return execute_linked_sealed_unit_stage(target, pass, input, options, limits, counters);
    }

    counters.linked_document_calls += 1;
    let document = encode_hir_unit_document_for_stage(target, None, input)?;
    counters.sexp_encodes += 1;
    let candidate = run_in_process_document_transform(
        target,
        pass,
        &document,
        Some((None, input)),
        options,
        limits,
    )?;
    if candidate.unchanged {
        Ok(StageCandidate::Unchanged)
    } else {
        counters.sexp_decodes += 1;
        Ok(StageCandidate::Artifact(candidate.artifact))
    }
}

fn execute_dispatched_unit_stage(
    target: StageTarget<'_>,
    input: &HirArtifact,
    options: &PassOptions,
    limits: TransformLimits,
    counters: &mut PassTransportCounters,
) -> Result<StageCandidate, PassProcessError> {
    if target.provider.in_process || in_process_pass(&target.provider.path).is_some() {
        return execute_linked_unit_stage(
            target.stage_index,
            target.requested_pass,
            target.provider,
            input,
            options,
            limits,
            counters,
        );
    }

    counters.external_process_calls += 1;
    let document = encode_hir_unit_document_for_stage(target, None, input)?;
    counters.sexp_encodes += 1;
    let candidate = run_external_transform(
        target.stage_index,
        target.requested_pass,
        target.provider,
        &document,
        limits,
    )?;
    counters.sexp_decodes += 1;
    Ok(StageCandidate::Artifact(candidate.artifact))
}

/// Unified single-unit [`UnitPassStageAdapter`] routing linked passes via
/// [`PassInput::SealedIr`] (zero S-expression encode/decode when
/// `supports_sealed_ir()` is true) and external/document passes via
/// [`super::pass_process`].
#[derive(Clone, Debug, Default)]
pub struct DispatchingUnitPassAdapter {
    limits: TransformLimits,
    pass_options: PassOptions,
    counters: PassTransportCounters,
}

impl DispatchingUnitPassAdapter {
    /// Construct a new unified adapter applying `limits` to every stage invocation.
    #[must_use]
    pub fn new(limits: TransformLimits) -> Self {
        Self {
            limits,
            pass_options: PassOptions::default(),
            counters: PassTransportCounters::default(),
        }
    }

    /// Attach typed [`PassOptions`] forwarded to linked pass invocations.
    #[must_use]
    pub fn with_pass_options(mut self, options: PassOptions) -> Self {
        self.pass_options = options;
        self
    }

    /// Bounded I/O and timeout limits applied to each stage invocation.
    #[must_use]
    pub fn limits(&self) -> TransformLimits {
        self.limits
    }

    /// Typed [`PassOptions`] forwarded to linked pass invocations.
    #[must_use]
    pub fn pass_options(&self) -> &PassOptions {
        &self.pass_options
    }

    /// Transport instrumentation counters accumulated across executed stages.
    #[must_use]
    pub fn counters(&self) -> PassTransportCounters {
        self.counters
    }

    /// Reset accumulated transport instrumentation counters to zero.
    pub fn reset_counters(&mut self) {
        self.counters = PassTransportCounters::default();
    }
}

impl UnitPassStageAdapter for DispatchingUnitPassAdapter {
    fn execute_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &HirArtifact,
    ) -> Result<StageCandidate, PassProcessError> {
        let target = StageTarget {
            stage_index: stage.stage_index,
            requested_pass: &stage.requested_name,
            provider: &provider.identity,
        };
        execute_dispatched_unit_stage(
            target,
            input,
            &self.pass_options,
            self.limits,
            &mut self.counters,
        )
    }
}

/// Candidate output returned by one [`PackagePassStageAdapter`] stage invocation.
#[derive(Clone, Debug)]
pub enum PackageStageCandidate {
    /// Stage left the input package and all module artifacts unchanged.
    Unchanged,
    /// Stage returned a candidate package generation for D1 validation.
    Package(SealedHirPackage),
}

/// Typed stage adapter invoked once per ordered stage occurrence in a package-mode [`PassPlan`].
pub trait PackagePassStageAdapter {
    /// Execute one planned HIR pass stage against an immutable checked package.
    ///
    /// # Errors
    ///
    /// Returns [`PassProcessError`] when the stage fails to run, times out, refuses,
    /// or returns malformed or mismatched output.
    fn execute_package_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &SealedHirPackage,
    ) -> Result<PackageStageCandidate, PassProcessError>;

    /// Execute and atomically D1-validate one planned stage with caller-supplied
    /// `external_defs` context.
    ///
    /// Default implementation delegates to [`Self::execute_package_stage`] and
    /// validates the resulting candidate through [`validate_pass_package_artifacts`].
    #[doc(hidden)]
    #[allow(clippy::result_large_err)]
    fn execute_validated_package_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &SealedHirPackage,
        external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    ) -> Result<ValidatedPassPackage, PackagePassPipelineError> {
        let stage_ctx = PassStageContext::for_stage(
            stage.stage_index,
            &stage.requested_name,
            provider.identity.to_string(),
        );
        let candidate = self
            .execute_package_stage(stage, provider, input)
            .map_err(PackagePassPipelineError::from_process_error)?;
        let (candidate_pkg, candidate_artifacts) = match candidate {
            PackageStageCandidate::Unchanged => (input.package.clone(), input.artifacts.clone()),
            PackageStageCandidate::Package(sealed) => (sealed.package, sealed.artifacts),
        };
        validate_pass_package_artifacts(
            &input.package,
            &input.artifacts,
            candidate_pkg,
            candidate_artifacts,
            external_defs,
            Some(&stage_ctx),
        )
        .map_err(|err| PackagePassPipelineError::from_package_error(stage, &provider.identity, err))
    }
}

/// Invoke one linked [`InProcessPass`] over a compiler-owned [`SealedHirPackage`]
/// without S-expression text round-tripping.
///
/// # Errors
///
/// Returns [`PassProcessError`] if the linked pass is not registered, does not
/// support `SealedIr`, panics, returns an error/refusal, returns an unexpected
/// output variant, or returns a mismatched `SealedIr` concrete payload type.
pub fn execute_linked_package_stage(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    input: &SealedHirPackage,
    options: &PassOptions,
    limits: TransformLimits,
    counters: &mut PassTransportCounters,
) -> Result<PackageStageCandidate, PassProcessError> {
    let target = StageTarget {
        stage_index,
        requested_pass,
        provider,
    };
    let Some(pass) = in_process_pass(&provider.path) else {
        return Err(missing_in_process_pass_error(target));
    };

    if !pass.supports_sealed_ir() {
        return Err(PassProcessError {
            stage_index,
            requested_pass: requested_pass.to_owned(),
            provider: provider.clone(),
            kind: PassProcessErrorKind::ExecutionFailed,
            expected_contract: Some("linked pass with `supports_sealed_ir() == true`".to_owned()),
            actual_contract: Some("`supports_sealed_ir() == false`".to_owned()),
            reason: format!(
                "linked pass `{}` does not support sealed in-memory package HIR",
                provider.name
            ),
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            status: exit_status::UNAVAILABLE,
        });
    }

    counters.linked_sealed_calls += 1;
    let request = PassRequest::sealed_ir(input).with_options(options.clone());
    let output = invoke_in_process_pass_guarded(
        target,
        pass,
        request,
        "`PassOutput::Unchanged` or `PassOutput::SealedIr(SealedHirPackage)`",
        limits,
    )?;

    match output {
        PassOutput::Unchanged => Ok(PackageStageCandidate::Unchanged),
        PassOutput::SealedIr(boxed) => {
            let replacement =
                downcast_sealed_output::<SealedHirPackage>(target, boxed, "SealedHirPackage")?;
            Ok(PackageStageCandidate::Package(*replacement))
        }
        PassOutput::Document(_) => Err(unexpected_sealed_output_error(
            target,
            "SealedHirPackage",
            "`PassOutput::Document`",
        )),
        PassOutput::PackageWritten => Err(unexpected_sealed_output_error(
            target,
            "SealedHirPackage",
            "`PassOutput::PackageWritten`",
        )),
    }
}

/// Package-mode [`PackagePassStageAdapter`] executing linked passes via
/// [`PassInput::SealedIr`] over [`SealedHirPackage`] values.
#[derive(Clone, Debug, Default)]
pub struct LinkedPackagePassAdapter {
    limits: TransformLimits,
    pass_options: PassOptions,
    counters: PassTransportCounters,
}

impl LinkedPackagePassAdapter {
    /// Construct a new linked package-pass adapter applying `limits` to every stage.
    #[must_use]
    pub fn new(limits: TransformLimits) -> Self {
        Self {
            limits,
            pass_options: PassOptions::default(),
            counters: PassTransportCounters::default(),
        }
    }

    /// Attach typed [`PassOptions`] forwarded to linked pass invocations.
    #[must_use]
    pub fn with_pass_options(mut self, options: PassOptions) -> Self {
        self.pass_options = options;
        self
    }

    /// Bounded I/O and timeout limits applied to each stage invocation.
    #[must_use]
    pub fn limits(&self) -> TransformLimits {
        self.limits
    }

    /// Typed [`PassOptions`] forwarded to linked pass invocations.
    #[must_use]
    pub fn pass_options(&self) -> &PassOptions {
        &self.pass_options
    }

    /// Transport instrumentation counters accumulated across executed package stages.
    #[must_use]
    pub fn counters(&self) -> PassTransportCounters {
        self.counters
    }

    /// Reset accumulated transport instrumentation counters to zero.
    pub fn reset_counters(&mut self) {
        self.counters = PassTransportCounters::default();
    }
}

impl PackagePassStageAdapter for LinkedPackagePassAdapter {
    fn execute_package_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &SealedHirPackage,
    ) -> Result<PackageStageCandidate, PassProcessError> {
        if !provider.identity.in_process && in_process_pass(&provider.identity.path).is_none() {
            return Err(PassProcessError {
                stage_index: stage.stage_index,
                requested_pass: stage.requested_name.clone(),
                provider: provider.identity.clone(),
                kind: PassProcessErrorKind::SpawnFailed,
                expected_contract: Some("linked in-process package pass provider".to_owned()),
                actual_contract: Some(format!("external `{}`", provider.identity.path.display())),
                reason: format!(
                    "in-process package pass executor requires a linked `InProcessPass`; `{}` is external",
                    provider.identity.name
                ),
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::UNAVAILABLE,
            });
        }
        execute_linked_package_stage(
            stage.stage_index,
            &stage.requested_name,
            &provider.identity,
            input,
            &self.pass_options,
            self.limits,
            &mut self.counters,
        )
    }
}

fn transport_error_to_process_error(err: PassPackageTransportError) -> PassProcessError {
    let kind = match err.kind {
        PassPackageTransportErrorKind::InvalidInput => PassProcessErrorKind::InvalidInput,
        PassPackageTransportErrorKind::StagingFailed
        | PassPackageTransportErrorKind::SpawnFailed => PassProcessErrorKind::SpawnFailed,
        PassPackageTransportErrorKind::Timeout => PassProcessErrorKind::Timeout,
        PassPackageTransportErrorKind::OversizedOutput => PassProcessErrorKind::OversizedOutput,
        PassPackageTransportErrorKind::InvalidUtf8 => PassProcessErrorKind::InvalidUtf8,
        PassPackageTransportErrorKind::Refusal => PassProcessErrorKind::Refusal,
        PassPackageTransportErrorKind::ExecutionFailed
        | PassPackageTransportErrorKind::InputClobbered => PassProcessErrorKind::ExecutionFailed,
        PassPackageTransportErrorKind::InvalidOutputLayout
        | PassPackageTransportErrorKind::ValidationRejected => PassProcessErrorKind::InvalidOutput,
    };
    PassProcessError {
        stage_index: err.stage_index,
        requested_pass: err.requested_pass,
        provider: err.provider,
        kind,
        expected_contract: err.expected_contract,
        actual_contract: err.actual_contract,
        reason: err.reason,
        refusals: err.refusals,
        stderr_lines: err.stderr_lines,
        status: err.status,
    }
}

/// Unified package-mode [`PackagePassStageAdapter`] routing linked
/// `supports_sealed_ir()` passes via [`LinkedPackagePassAdapter`] (`SealedIr`,
/// zero S-expression round-trips) and external or non-sealed passes via
/// [`super::pass_package_transport::transform_planned_package_stage`]
/// (`transform --package <in> --out-dir <out>` + D1).
#[derive(Clone, Debug, Default)]
pub struct DispatchingPackagePassAdapter {
    limits: PackageTransformLimits,
    pass_options: PassOptions,
    counters: PassTransportCounters,
}

impl DispatchingPackagePassAdapter {
    /// Construct a new unified package adapter applying `limits` to process execution.
    #[must_use]
    pub fn new(limits: TransformLimits) -> Self {
        Self {
            limits: PackageTransformLimits {
                process: limits,
                ..PackageTransformLimits::default()
            },
            pass_options: PassOptions::default(),
            counters: PassTransportCounters::default(),
        }
    }

    /// Override full package transport limits (timeouts, stdout/stderr, and manifest/module caps).
    #[must_use]
    pub fn with_package_limits(mut self, limits: PackageTransformLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Attach typed [`PassOptions`] forwarded to linked pass invocations.
    #[must_use]
    pub fn with_pass_options(mut self, options: PassOptions) -> Self {
        self.pass_options = options;
        self
    }

    /// Bounded process limits applied to each stage invocation.
    #[must_use]
    pub fn limits(&self) -> TransformLimits {
        self.limits.process
    }

    /// Full package transport limits applied to external/non-sealed stages.
    #[must_use]
    pub fn package_limits(&self) -> PackageTransformLimits {
        self.limits
    }

    /// Typed [`PassOptions`] forwarded to linked pass invocations.
    #[must_use]
    pub fn pass_options(&self) -> &PassOptions {
        &self.pass_options
    }

    /// Transport instrumentation counters accumulated across executed package stages.
    #[must_use]
    pub fn counters(&self) -> PassTransportCounters {
        self.counters
    }

    /// Reset accumulated transport instrumentation counters to zero.
    pub fn reset_counters(&mut self) {
        self.counters = PassTransportCounters::default();
    }

    fn should_route_sealed_linked(provider: &PassProviderIdentity) -> bool {
        match in_process_pass(&provider.path) {
            Some(pass) => pass.supports_sealed_ir(),
            None => provider.in_process,
        }
    }

    #[allow(clippy::result_large_err)]
    fn run_transport_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &SealedHirPackage,
        external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    ) -> Result<super::pass_package_transport::PassPackageTransformResult, PassPackageTransportError>
    {
        if in_process_pass(&provider.identity.path).is_some() {
            self.counters.linked_document_calls += 1;
        } else {
            self.counters.external_process_calls += 1;
        }
        self.counters.sexp_encodes += input.artifacts.len() as u64;
        let result = transform_planned_package_stage(
            stage,
            provider,
            &input.package,
            &input.artifacts,
            external_defs,
            self.limits,
        )?;
        if !result.unchanged {
            self.counters.sexp_decodes += result.validated.units.len() as u64;
        }
        Ok(result)
    }
}

impl PackagePassStageAdapter for DispatchingPackagePassAdapter {
    fn execute_package_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &SealedHirPackage,
    ) -> Result<PackageStageCandidate, PassProcessError> {
        if Self::should_route_sealed_linked(&provider.identity) {
            return execute_linked_package_stage(
                stage.stage_index,
                &stage.requested_name,
                &provider.identity,
                input,
                &self.pass_options,
                self.limits.process,
                &mut self.counters,
            );
        }

        let result = self
            .run_transport_stage(stage, provider, input, None)
            .map_err(transport_error_to_process_error)?;
        if result.unchanged {
            return Ok(PackageStageCandidate::Unchanged);
        }
        let artifacts = result
            .validated
            .units
            .into_iter()
            .map(|unit| unit.artifact)
            .collect();
        Ok(PackageStageCandidate::Package(SealedHirPackage {
            package: result.validated.package,
            artifacts,
        }))
    }

    fn execute_validated_package_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &SealedHirPackage,
        external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    ) -> Result<ValidatedPassPackage, PackagePassPipelineError> {
        if Self::should_route_sealed_linked(&provider.identity) {
            let stage_ctx = PassStageContext::for_stage(
                stage.stage_index,
                &stage.requested_name,
                provider.identity.to_string(),
            );
            let candidate = execute_linked_package_stage(
                stage.stage_index,
                &stage.requested_name,
                &provider.identity,
                input,
                &self.pass_options,
                self.limits.process,
                &mut self.counters,
            )
            .map_err(PackagePassPipelineError::from_process_error)?;
            let (candidate_pkg, candidate_artifacts) = match candidate {
                PackageStageCandidate::Unchanged => {
                    (input.package.clone(), input.artifacts.clone())
                }
                PackageStageCandidate::Package(sealed) => (sealed.package, sealed.artifacts),
            };
            return validate_pass_package_artifacts(
                &input.package,
                &input.artifacts,
                candidate_pkg,
                candidate_artifacts,
                external_defs,
                Some(&stage_ctx),
            )
            .map_err(|err| {
                PackagePassPipelineError::from_package_error(stage, &provider.identity, err)
            });
        }

        let result = self
            .run_transport_stage(stage, provider, input, external_defs)
            .map_err(|mut err| {
                if let Some(pkg_err) = err.package_error.take() {
                    PackagePassPipelineError::from_package_error(
                        stage,
                        &provider.identity,
                        *pkg_err,
                    )
                } else {
                    PackagePassPipelineError::from_process_error(transport_error_to_process_error(
                        err,
                    ))
                }
            })?;
        Ok(result.validated)
    }
}

/// Provenance and admitted package delta recorded for one executed package stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageStageExecutionRecord {
    /// Zero-based stage index in [`PassPlan::stages`].
    pub stage_index: usize,
    /// Exact pass name requested at this stage.
    pub requested_name: String,
    /// Resolved pass provider identity that executed this stage.
    pub provider: PassProviderIdentity,
    /// Package-wide delta summary classified by D1 validation.
    pub delta: PackagePassDelta,
}

/// Output of an ordered package-mode HIR pass pipeline execution.
pub struct PackagePassPipelineOutput {
    /// Normalized validated [`EmitterPackage`] after the final stage.
    pub package: EmitterPackage,
    /// Validated per-module [`HirArtifact`] units aligned with `package.modules`.
    pub artifacts: Vec<HirArtifact>,
    /// Reconstructed [`LoadedUnit`] values from the final D1 validation, or `None` when zero stages ran.
    pub loaded_units: Option<Vec<LoadedUnit>>,
    /// Ordered execution records matching [`PassPlan::stages`] one-for-one.
    pub stages: Vec<PackageStageExecutionRecord>,
}

impl fmt::Debug for PackagePassPipelineOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackagePassPipelineOutput")
            .field("entry", &self.package.entry)
            .field("module_count", &self.artifacts.len())
            .field("stages", &self.stages)
            .field("has_loaded_units", &self.loaded_units.is_some())
            .finish_non_exhaustive()
    }
}

/// Failure category returned by package-mode HIR pass pipeline execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackagePassPipelineErrorKind {
    /// Package executor was given a single-unit [`PassPlan`] (`!plan.package()`).
    UnitPlanUnsupported,
    /// Planned stage referenced a missing provider entry in [`PassPlan`].
    InvalidPlan,
    /// Stage adapter failed while executing a stage or downcasting its sealed output.
    StageExecution,
    /// D1 package validation rejected the candidate generation before advancing.
    ValidationRejected,
}

/// Stage-attributed error returned when package-mode HIR pass pipeline execution fails.
#[derive(Debug)]
pub struct PackagePassPipelineError {
    /// Failure category.
    pub kind: PackagePassPipelineErrorKind,
    /// Zero-based stage index where failure occurred, when tied to a stage.
    pub stage_index: Option<usize>,
    /// Exact pass name requested at the failing stage, when tied to a stage.
    pub requested_name: Option<String>,
    /// Selected provider identity at the failing stage, when tied to a stage.
    pub provider: Option<PassProviderIdentity>,
    /// Offending module `effective_unit_id()` preserved from D1 [`PassPackageError`], when known.
    pub module_id: Option<String>,
    /// Originating source path preserved from D1 [`PassPackageError`], when known.
    pub source_path: Option<String>,
    /// Underlying stage execution error when `kind` is [`PackagePassPipelineErrorKind::StageExecution`].
    pub process_error: Option<Box<PassProcessError>>,
    /// Underlying D1 validation error when `kind` is [`PackagePassPipelineErrorKind::ValidationRejected`].
    pub package_error: Option<Box<PassPackageError>>,
    /// Concise failure explanation without raw HIR or source bodies.
    pub reason: String,
    /// Protocol `sysexits.h`-style exit status class (`exit_status::*`).
    pub status: i32,
}

impl PackagePassPipelineError {
    fn unit_plan_unsupported() -> Self {
        Self {
            kind: PackagePassPipelineErrorKind::UnitPlanUnsupported,
            stage_index: None,
            requested_name: None,
            provider: None,
            module_id: None,
            source_path: None,
            process_error: None,
            package_error: None,
            reason: "package-mode HIR pass executor requires a package-mode pass plan".to_owned(),
            status: exit_status::UNAVAILABLE,
        }
    }

    fn missing_provider(stage: &PlannedPassStage) -> Self {
        Self {
            kind: PackagePassPipelineErrorKind::InvalidPlan,
            stage_index: Some(stage.stage_index),
            requested_name: Some(stage.requested_name.clone()),
            provider: None,
            module_id: None,
            source_path: None,
            process_error: None,
            package_error: None,
            reason: format!(
                "pass plan missing provider index {} for stage `{}`",
                stage.provider_index, stage.requested_name
            ),
            status: exit_status::SOFTWARE,
        }
    }

    fn from_process_error(err: PassProcessError) -> Self {
        let stage_index = Some(err.stage_index);
        let requested_name = Some(err.requested_pass.clone());
        let provider = Some(err.provider.clone());
        let reason = err.reason.clone();
        let status = err.status;
        Self {
            kind: PackagePassPipelineErrorKind::StageExecution,
            stage_index,
            requested_name,
            provider,
            module_id: None,
            source_path: None,
            process_error: Some(Box::new(err)),
            package_error: None,
            reason,
            status,
        }
    }

    fn from_package_error(
        stage: &PlannedPassStage,
        provider: &PassProviderIdentity,
        err: PassPackageError,
    ) -> Self {
        let status = match err.pass_result_error.as_ref().map(|res| res.kind) {
            Some(PassResultErrorKind::IncompatibleSchemaOrShape) => exit_status::CONFIG,
            _ => exit_status::DATA_ERROR,
        };
        let module_id = err.module_id.clone();
        let source_path = err.source_path.clone();
        let reason = format!("{}: {}", err.delta_kind, err.detail);
        Self {
            kind: PackagePassPipelineErrorKind::ValidationRejected,
            stage_index: Some(stage.stage_index),
            requested_name: Some(stage.requested_name.clone()),
            provider: Some(provider.clone()),
            module_id,
            source_path,
            process_error: None,
            package_error: Some(Box::new(err)),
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

impl fmt::Display for PackagePassPipelineError {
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
            write!(f, "package pass pipeline")?;
        }

        if let Some(module_id) = &self.module_id {
            write!(f, " module `{module_id}`")?;
        }
        if let Some(source_path) = &self.source_path {
            write!(f, " at {source_path}")?;
        }
        write!(f, ": {}", self.reason)
    }
}

impl Error for PackagePassPipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        if let Some(err) = &self.package_error {
            return Some(err.as_ref());
        }
        if let Some(err) = &self.process_error {
            return Some(err.as_ref());
        }
        None
    }
}

/// Execute an ordered package-mode HIR pass pipeline over immutable checked
/// package inputs using [`DispatchingPackagePassAdapter`].
///
/// Routes linked `supports_sealed_ir()` package passes directly in-process via
/// [`PassInput::SealedIr`] with zero S-expression serialization, while external
/// executables and non-sealed passes run through `pass_package_transport`.
///
/// # Errors
///
/// Returns [`PackagePassPipelineError`] if `plan` is not a package plan, or if
/// any stage fails execution, sealed payload downcasting, or D1 package validation.
#[allow(clippy::result_large_err)]
pub fn execute_package_pass_pipeline(
    plan: &PassPlan,
    initial_package: &EmitterPackage,
    initial_artifacts: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    limits: TransformLimits,
) -> Result<PackagePassPipelineOutput, PackagePassPipelineError> {
    let mut adapter = DispatchingPackagePassAdapter::new(limits);
    execute_package_pass_pipeline_with(
        plan,
        initial_package,
        initial_artifacts,
        external_defs,
        &mut adapter,
    )
}

/// Execute an ordered package-mode HIR pass pipeline via [`DispatchingPackagePassAdapter`]
/// and return both the validated output and transport instrumentation counters.
///
/// # Errors
///
/// Returns [`PackagePassPipelineError`] if `plan` is not a package plan, or if
/// any stage fails execution, sealed payload downcasting, or D1 package validation.
#[allow(clippy::result_large_err)]
pub fn execute_package_pass_pipeline_tracked(
    plan: &PassPlan,
    initial_package: &EmitterPackage,
    initial_artifacts: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    limits: TransformLimits,
) -> Result<(PackagePassPipelineOutput, PassTransportCounters), PackagePassPipelineError> {
    let mut adapter = DispatchingPackagePassAdapter::new(limits);
    let output = execute_package_pass_pipeline_with(
        plan,
        initial_package,
        initial_artifacts,
        external_defs,
        &mut adapter,
    )?;
    Ok((output, adapter.counters()))
}

/// Execute an ordered package-mode HIR pass pipeline over immutable checked
/// package inputs using a caller-supplied [`PackagePassStageAdapter`].
///
/// Never mutates `initial_package` or `initial_artifacts`. Runs each stage in
/// exact [`PassPlan::stages`] order and validates every candidate generation
/// atomically through D1 before advancing.
///
/// # Errors
///
/// Returns [`PackagePassPipelineError`] if `plan` is not a package plan, if a
/// stage references a missing provider index, or if any stage fails execution
/// or D1 package validation.
#[allow(clippy::result_large_err)]
pub fn execute_package_pass_pipeline_with<A: PackagePassStageAdapter + ?Sized>(
    plan: &PassPlan,
    initial_package: &EmitterPackage,
    initial_artifacts: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    adapter: &mut A,
) -> Result<PackagePassPipelineOutput, PackagePassPipelineError> {
    if !plan.package() {
        return Err(PackagePassPipelineError::unit_plan_unsupported());
    }

    if plan.is_empty() {
        return Ok(PackagePassPipelineOutput {
            package: initial_package.clone(),
            artifacts: initial_artifacts.to_vec(),
            loaded_units: None,
            stages: Vec::new(),
        });
    }

    let mut current = SealedHirPackage {
        package: initial_package.clone(),
        artifacts: initial_artifacts.to_vec(),
    };
    let mut final_loaded_units: Option<Vec<LoadedUnit>> = None;
    let mut stages = Vec::with_capacity(plan.len());

    for stage in plan.stages() {
        let Some(provider) = plan.provider(stage) else {
            return Err(PackagePassPipelineError::missing_provider(stage));
        };

        let validated =
            adapter.execute_validated_package_stage(stage, provider, &current, external_defs)?;

        let mut next_artifacts = Vec::with_capacity(validated.units.len());
        let mut next_loaded = Vec::with_capacity(validated.units.len());
        for unit in validated.units {
            next_artifacts.push(unit.artifact);
            next_loaded.push(unit.loaded);
        }

        stages.push(PackageStageExecutionRecord {
            stage_index: stage.stage_index,
            requested_name: stage.requested_name.clone(),
            provider: provider.identity.clone(),
            delta: validated.delta,
        });

        current = SealedHirPackage {
            package: validated.package,
            artifacts: next_artifacts,
        };
        final_loaded_units = Some(next_loaded);
    }

    Ok(PackagePassPipelineOutput {
        package: current.package,
        artifacts: current.artifacts,
        loaded_units: final_loaded_units,
        stages,
    })
}

#[cfg(test)]
#[path = "linked_pass_test.rs"]
mod tests;
