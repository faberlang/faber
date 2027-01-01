//! Bounded external HIR pass `transform` subprocess execution and unit document decoding.
//!
//! Invokes a resolved pass provider (`PassProviderIdentity`) at most once per
//! planned stage occurrence, pipes one validated `+++ sexp hir` unit document to
//! `stdin` while concurrently draining bounded `stdout` and `stderr`, enforces
//! wall-clock timeouts with child kill and reap, checks exit status and structured
//! refusals strictly, validates single-section `+++ sexp hir` framing on `stdout`,
//! and decodes the candidate [`radix_hir_fhir::HirArtifact`].
//!
//! This module owns process transport and wire decoding only; semantic stage
//! acceptance (`#4858`) and package transport (`#4862`) layer on top of it.

use std::fmt;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use faber_cli::emitter_protocol::faber_emitter_api::{
    EmitterError, InProcessPass, PassOptions, PassOutput, PassRequest,
};
pub use faber_cli::emitter_protocol::{
    Failure, PASS_SECTION_MARKER, PASS_TRANSFORM_VERB, PassProviderIdentity, PassStageFailure,
    PassStageFailureKind, Refusal, in_process_pass, parse_refusals, plugin_exit_failure_status,
    split_document, validate_hir_unit_document,
};
use faber_cli::exit_status;
use radix_hir_fhir::HirArtifact;

use super::pass_plan::{PlannedPassStage, ResolvedPassProvider};
use super::phase_counts;

pub use super::pass_package_transport::{
    DEFAULT_MAX_MODULE_DOCUMENT_BYTES, DEFAULT_MAX_PACKAGE_MANIFEST_BYTES,
    DEFAULT_MAX_TOTAL_PACKAGE_BYTES, PACKAGE_MANIFEST_FILE_NAME, PackageTransformLimits,
    PassPackageTransformResult, PassPackageTransportError, PassPackageTransportErrorKind,
    transform_hir_package, transform_planned_package_stage,
};

/// Default wall-clock timeout for one external HIR pass `transform` invocation.
pub const DEFAULT_TRANSFORM_TIMEOUT: Duration = Duration::from_secs(60);

/// Default maximum stdout byte count accepted from one external HIR pass `transform` invocation.
pub const DEFAULT_MAX_STDOUT_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum stderr byte count captured from one external HIR pass `transform` invocation.
pub const DEFAULT_MAX_STDERR_BYTES: usize = 1024 * 1024;

/// Bounded I/O limits applied when executing one HIR pass `transform` invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransformLimits {
    /// Maximum wall-clock duration allowed for an external `transform` process.
    pub timeout: Duration,
    /// Maximum stdout bytes accepted for the transformed `+++ sexp hir` document.
    pub max_stdout_bytes: usize,
    /// Maximum stderr bytes retained from the pass process.
    pub max_stderr_bytes: usize,
}

impl Default for TransformLimits {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_TRANSFORM_TIMEOUT,
            max_stdout_bytes: DEFAULT_MAX_STDOUT_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        }
    }
}

/// Failure category returned by external or in-process HIR pass execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassProcessErrorKind {
    /// Pass executable could not be spawned, linked pass was missing, or I/O thread failed.
    SpawnFailed,
    /// Subprocess exceeded the configured `transform` wall-clock timeout.
    Timeout,
    /// Subprocess or linked provider emitted more stdout bytes than `max_stdout_bytes`.
    OversizedOutput,
    /// Subprocess stdout was not valid UTF-8.
    InvalidUtf8,
    /// Provider emitted structured refusal record(s) on stderr.
    Refusal,
    /// Provider exited non-zero, terminated by signal, or emitted malformed refusal JSON.
    ExecutionFailed,
    /// Caller-supplied input document or artifact could not be framed/encoded.
    InvalidInput,
    /// Pass output failed strict `+++ sexp hir` framing or `decode_sexp` validation.
    InvalidOutput,
}

/// Stage-attributed error returned when running an HIR pass `transform` invocation.
///
/// Human-readable messages always include the one-based stage index (`stage_index + 1`)
/// and exact pass name while omitting raw HIR or source bodies.
#[derive(Debug)]
pub struct PassProcessError {
    /// Zero-based stage index in the pass pipeline.
    pub stage_index: usize,
    /// Exact pass name requested for this stage.
    pub requested_pass: String,
    /// Selected pass provider identity.
    pub provider: PassProviderIdentity,
    /// Failure category.
    pub kind: PassProcessErrorKind,
    /// Expected contract or format summary, when applicable.
    pub expected_contract: Option<String>,
    /// Actual observed outcome summary, when applicable.
    pub actual_contract: Option<String>,
    /// Concise failure explanation (without raw HIR or source text).
    pub reason: String,
    /// Structured refusal records parsed from stderr.
    pub refusals: Vec<Refusal>,
    /// Verbatim non-refusal stderr lines captured from the provider (bounded).
    pub stderr_lines: Vec<String>,
    /// Protocol `sysexits.h`-style exit status class (`exit_status::*`).
    pub status: i32,
}

impl PassProcessError {
    /// Convert this process error into a [`PassStageFailure`] for pipeline reporting.
    ///
    /// Preserves the zero-based `stage_index` field on [`PassStageFailure`] while
    /// including the one-based stage number and pass name in [`PassStageFailure::reason`].
    #[must_use]
    pub fn into_stage_failure(self) -> PassStageFailure {
        let one_based = self.stage_index.saturating_add(1);
        let kind = match self.kind {
            PassProcessErrorKind::Refusal => PassStageFailureKind::Refusal,
            PassProcessErrorKind::OversizedOutput
            | PassProcessErrorKind::InvalidUtf8
            | PassProcessErrorKind::InvalidOutput => PassStageFailureKind::InvalidOutput,
            PassProcessErrorKind::SpawnFailed
            | PassProcessErrorKind::Timeout
            | PassProcessErrorKind::ExecutionFailed
            | PassProcessErrorKind::InvalidInput => PassStageFailureKind::ExecutionFailed,
        };
        let reason = match self.kind {
            PassProcessErrorKind::Refusal => {
                if let Some(first) = self.refusals.first() {
                    format!(
                        "pass #{one_based} (`{}`) refused by `{}`: [{}] {}",
                        self.requested_pass, self.provider.name, first.category, first.message
                    )
                } else {
                    format!(
                        "pass #{one_based} (`{}`): {}",
                        self.requested_pass, self.reason
                    )
                }
            }
            _ => format!(
                "pass #{one_based} (`{}`): {}",
                self.requested_pass, self.reason
            ),
        };
        PassStageFailure {
            stage_index: self.stage_index,
            requested_pass: self.requested_pass,
            provider: self.provider,
            kind,
            expected_contract: self.expected_contract,
            actual_contract: self.actual_contract,
            reason,
            refusals: self.refusals,
            stderr_lines: self.stderr_lines,
            status: self.status,
        }
    }

    /// Convert this process error into the shared protocol [`Failure`].
    #[must_use]
    pub fn to_failure(&self) -> Failure {
        if let Some(first) = self.refusals.first() {
            return Failure::refusal(self.status, first);
        }
        Failure::new(self.status, self.to_string())
    }
}

impl fmt::Display for PassProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "pass #{} (`{}` via {}): {}",
            self.stage_index.saturating_add(1),
            self.requested_pass,
            self.provider,
            self.reason
        )?;
        if let (Some(expected), Some(actual)) = (&self.expected_contract, &self.actual_contract) {
            write!(f, " (expected {expected}, got {actual})")?;
        }
        Ok(())
    }
}

impl std::error::Error for PassProcessError {}

/// Decoded candidate output produced by one unit-mode HIR pass invocation.
///
/// Carrying the decoded [`HirArtifact`] keeps subprocess I/O and wire decoding
/// strictly separate from C1 semantic stage acceptance (`#4858`).
#[derive(Debug, Clone)]
pub struct PassTransformCandidate {
    /// Optional `+++ toml` header preserved from the pass output document.
    pub toml_header: Option<String>,
    /// Decoded candidate HIR artifact.
    pub artifact: HirArtifact,
    /// Bounded non-refusal stderr lines emitted by the pass on exit 0.
    pub stderr_lines: Vec<String>,
    /// Whether an in-process pass short-circuited via `PassOutput::Unchanged`.
    pub unchanged: bool,
}

/// Format an optional `+++ toml` header and HIR S-expression body into one
/// `+++ sexp hir` unit transport document.
#[must_use]
pub fn format_hir_unit_document(toml_header: Option<&str>, sexp_body: &str) -> String {
    let mut out = String::new();
    if let Some(header) = toml_header {
        out.push_str("+++ toml\n");
        let trimmed = header.trim_end();
        if !trimmed.is_empty() {
            out.push_str(trimmed);
            out.push('\n');
        }
        out.push('\n');
    }
    out.push_str("+++ sexp hir\n");
    out.push_str(sexp_body.trim_end_matches('\n'));
    out.push('\n');
    out
}

/// Encode a [`HirArtifact`] and wrap it in a single `+++ sexp hir` unit document.
///
/// # Errors
///
/// Returns an error description if `radix_hir_fhir::encode_sexp` rejects the artifact.
pub fn encode_hir_unit_document(
    toml_header: Option<&str>,
    artifact: &HirArtifact,
) -> Result<String, String> {
    let sexp = radix_hir_fhir::encode_sexp(artifact)
        .map_err(|err| format!("failed to encode HIR unit document: {err}"))?;
    Ok(format_hir_unit_document(toml_header, &sexp))
}

/// Strictly validate that `document` is one framed `+++ sexp hir` unit document
/// with no preamble text, no duplicate `+++ sexp hir` sections, and no extra sections.
///
/// Returns `(optional_toml_header, hir_section_body)`.
///
/// # Errors
///
/// Returns a concise structural reason without dumping the full document body.
pub fn validate_and_extract_hir_unit(document: &str) -> Result<(Option<String>, String), String> {
    for line in document.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("+++") {
            break;
        }
        return Err("HIR pass document contains unexpected content before `+++` marker".to_owned());
    }

    let (header, body) = validate_hir_unit_document(document)?;
    let (_, sections) = split_document(document);
    if sections.len() != 1 {
        let extra = sections
            .iter()
            .find(|(marker, _)| {
                !(marker == PASS_SECTION_MARKER
                    || marker
                        .strip_prefix(PASS_SECTION_MARKER)
                        .is_some_and(|rest| rest.starts_with(' ')))
            })
            .map_or("extra", |(marker, _)| marker.as_str());
        return Err(format!(
            "HIR pass document contains unexpected section `+++ {extra}`; expected only `+++ sexp hir`"
        ));
    }

    Ok((header, body))
}

/// Validate one `+++ sexp hir` unit document and decode its HIR S-expression body
/// into a [`HirArtifact`] via [`radix_hir_fhir::decode_sexp`].
///
/// # Errors
///
/// Returns a concise framing or decode failure without dumping raw HIR or source text.
pub fn decode_hir_unit_document(document: &str) -> Result<(Option<String>, HirArtifact), String> {
    let (header, body) = validate_and_extract_hir_unit(document)?;
    let artifact = radix_hir_fhir::decode_sexp(&body)
        .map_err(|err| format!("invalid HIR S-expression payload: {err}"))?;
    Ok((header, artifact))
}

/// Invoke a planned HIR pass stage once on an in-memory [`HirArtifact`] using
/// unit `+++ sexp hir` document transport.
///
/// # Errors
///
/// Returns [`PassProcessError`] attributed to the stage's index, requested name,
/// and provider on any framing, spawn, timeout, overflow, exit, refusal, or decode failure.
pub fn transform_planned_stage_artifact(
    stage: &PlannedPassStage,
    provider: &ResolvedPassProvider,
    toml_header: Option<&str>,
    input_artifact: &HirArtifact,
    limits: TransformLimits,
) -> Result<PassTransformCandidate, PassProcessError> {
    transform_hir_unit_artifact(
        stage.stage_index,
        &stage.requested_name,
        &provider.identity,
        toml_header,
        input_artifact,
        limits,
    )
}

/// Invoke a resolved HIR pass provider once on an in-memory [`HirArtifact`] using
/// unit `+++ sexp hir` document transport.
///
/// # Errors
///
/// Returns [`PassProcessError`] on encoding, spawn, timeout, overflow, exit, refusal,
/// framing, or HIR decode failure without modifying any caller-owned artifact or files.
pub fn transform_hir_unit_artifact(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    toml_header: Option<&str>,
    input_artifact: &HirArtifact,
    limits: TransformLimits,
) -> Result<PassTransformCandidate, PassProcessError> {
    if provider.in_process || in_process_pass(&provider.path).is_some() {
        let document = encode_hir_unit_document(toml_header, input_artifact).map_err(|reason| {
            PassProcessError {
                stage_index,
                requested_pass: requested_pass.to_owned(),
                provider: provider.clone(),
                kind: PassProcessErrorKind::InvalidInput,
                expected_contract: Some("valid encodable HirArtifact".to_owned()),
                actual_contract: Some(reason.clone()),
                reason,
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::DATA_ERROR,
            }
        })?;
        return run_in_process_transform(
            stage_index,
            requested_pass,
            provider,
            &document,
            Some((toml_header, input_artifact)),
            limits,
        );
    }

    let document = encode_hir_unit_document(toml_header, input_artifact).map_err(|reason| {
        PassProcessError {
            stage_index,
            requested_pass: requested_pass.to_owned(),
            provider: provider.clone(),
            kind: PassProcessErrorKind::InvalidInput,
            expected_contract: Some("valid encodable HirArtifact".to_owned()),
            actual_contract: Some(reason.clone()),
            reason,
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            status: exit_status::DATA_ERROR,
        }
    })?;
    run_external_transform(stage_index, requested_pass, provider, &document, limits)
}

/// Invoke a resolved HIR pass provider once on a framed `+++ sexp hir` unit document.
///
/// Validates `input_document` strictly before spawning any subprocess, invokes
/// `Command::new(&provider.path)` directly with [`PASS_TRANSFORM_VERB`], enforces
/// [`TransformLimits`], and validates + decodes the returned `+++ sexp hir` candidate.
///
/// # Errors
///
/// Returns [`PassProcessError`] on invalid input framing, spawn failure, timeout,
/// oversized output, invalid UTF-8, structured refusal, nonzero/signal exit,
/// invalid output framing, or HIR S-expression decode failure.
pub fn transform_hir_unit_document(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    input_document: &str,
    limits: TransformLimits,
) -> Result<PassTransformCandidate, PassProcessError> {
    if let Err(reason) = validate_and_extract_hir_unit(input_document) {
        return Err(PassProcessError {
            stage_index,
            requested_pass: requested_pass.to_owned(),
            provider: provider.clone(),
            kind: PassProcessErrorKind::InvalidInput,
            expected_contract: Some("one framed `+++ sexp hir` unit document".to_owned()),
            actual_contract: Some(reason.clone()),
            reason,
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            status: exit_status::DATA_ERROR,
        });
    }

    if provider.in_process || in_process_pass(&provider.path).is_some() {
        return run_in_process_transform(
            stage_index,
            requested_pass,
            provider,
            input_document,
            None,
            limits,
        );
    }

    run_external_transform(
        stage_index,
        requested_pass,
        provider,
        input_document,
        limits,
    )
}

#[derive(Clone, Copy)]
pub(crate) struct StageTarget<'a> {
    pub(crate) stage_index: usize,
    pub(crate) requested_pass: &'a str,
    pub(crate) provider: &'a PassProviderIdentity,
}

pub(crate) fn missing_in_process_pass_error(target: StageTarget<'_>) -> PassProcessError {
    PassProcessError {
        stage_index: target.stage_index,
        requested_pass: target.requested_pass.to_owned(),
        provider: target.provider.clone(),
        kind: PassProcessErrorKind::SpawnFailed,
        expected_contract: Some("registered in-process HIR pass".to_owned()),
        actual_contract: Some(format!("missing `{}`", target.provider.path.display())),
        reason: format!(
            "in-process pass `{}` at `{}` is not registered",
            target.provider.name,
            target.provider.path.display()
        ),
        refusals: Vec::new(),
        stderr_lines: Vec::new(),
        status: exit_status::UNAVAILABLE,
    }
}

pub(crate) fn emitter_error_to_process_error(
    target: StageTarget<'_>,
    err: &EmitterError,
    expected_contract: &str,
    limits: TransformLimits,
) -> PassProcessError {
    let status = plugin_exit_failure_status(Some(i32::from(err.status())));
    let stderr_bytes = err.to_stderr_bytes();
    let capped_len = stderr_bytes.len().min(limits.max_stderr_bytes);
    let stderr_text = String::from_utf8_lossy(&stderr_bytes[..capped_len]);
    let (refusals, stderr_lines) = parse_refusals(&stderr_text);
    let malformed_refusal = has_malformed_refusal_json(&stderr_text);
    let kind = if refusals.is_empty() {
        PassProcessErrorKind::ExecutionFailed
    } else {
        PassProcessErrorKind::Refusal
    };
    let reason = format_stderr_failure_reason(
        &target.provider.path,
        PASS_TRANSFORM_VERB,
        Some(i32::from(err.status())),
        status,
        &refusals,
        &stderr_lines,
        malformed_refusal,
    );
    let actual_contract = refusals
        .first()
        .map(|first| format!("refusal [{}]: {}", first.category, first.message))
        .or_else(|| Some(reason.clone()));
    PassProcessError {
        stage_index: target.stage_index,
        requested_pass: target.requested_pass.to_owned(),
        provider: target.provider.clone(),
        kind,
        expected_contract: Some(expected_contract.to_owned()),
        actual_contract,
        reason,
        refusals,
        stderr_lines,
        status,
    }
}

pub(crate) fn invoke_in_process_pass_guarded(
    target: StageTarget<'_>,
    pass: &dyn InProcessPass,
    request: PassRequest<'_>,
    expected_contract: &str,
    limits: TransformLimits,
) -> Result<PassOutput, PassProcessError> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pass.transform(request))) {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(err)) => Err(emitter_error_to_process_error(
            target,
            &err,
            expected_contract,
            limits,
        )),
        Err(payload) => {
            let panic_message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "runtime trap".to_owned());
            let err = EmitterError::Message {
                status: 1,
                message: format!(
                    "internal {} pass trap: {panic_message}",
                    target.provider.name
                ),
            };
            Err(emitter_error_to_process_error(
                target,
                &err,
                expected_contract,
                limits,
            ))
        }
    }
}

pub(crate) fn encode_hir_unit_document_for_stage(
    target: StageTarget<'_>,
    toml_header: Option<&str>,
    input_artifact: &HirArtifact,
) -> Result<String, PassProcessError> {
    encode_hir_unit_document(toml_header, input_artifact).map_err(|reason| PassProcessError {
        stage_index: target.stage_index,
        requested_pass: target.requested_pass.to_owned(),
        provider: target.provider.clone(),
        kind: PassProcessErrorKind::InvalidInput,
        expected_contract: Some("valid encodable HirArtifact".to_owned()),
        actual_contract: Some(reason.clone()),
        reason,
        refusals: Vec::new(),
        stderr_lines: Vec::new(),
        status: exit_status::DATA_ERROR,
    })
}

pub(crate) fn run_in_process_document_transform(
    target: StageTarget<'_>,
    pass: &dyn InProcessPass,
    input_document: &str,
    input_artifact: Option<(Option<&str>, &HirArtifact)>,
    pass_options: &PassOptions,
    limits: TransformLimits,
) -> Result<PassTransformCandidate, PassProcessError> {
    let output = invoke_in_process_pass_guarded(
        target,
        pass,
        PassRequest::document(input_document).with_options(pass_options.clone()),
        "exit status 0 with one framed `+++ sexp hir` document",
        limits,
    )?;

    match output {
        PassOutput::Unchanged => {
            if let Some((toml_header, artifact)) = input_artifact {
                return Ok(PassTransformCandidate {
                    toml_header: toml_header.map(str::to_owned),
                    artifact: artifact.clone(),
                    stderr_lines: Vec::new(),
                    unchanged: true,
                });
            }
            let (toml_header, artifact) =
                decode_hir_unit_document(input_document).map_err(|reason| PassProcessError {
                    stage_index: target.stage_index,
                    requested_pass: target.requested_pass.to_owned(),
                    provider: target.provider.clone(),
                    kind: PassProcessErrorKind::InvalidInput,
                    expected_contract: Some("valid decodable HIR input document".to_owned()),
                    actual_contract: Some(reason.clone()),
                    reason,
                    refusals: Vec::new(),
                    stderr_lines: Vec::new(),
                    status: exit_status::DATA_ERROR,
                })?;
            Ok(PassTransformCandidate {
                toml_header,
                artifact,
                stderr_lines: Vec::new(),
                unchanged: true,
            })
        }
        PassOutput::Document(output_doc) => {
            if output_doc.len() > limits.max_stdout_bytes {
                return Err(PassProcessError {
                    stage_index: target.stage_index,
                    requested_pass: target.requested_pass.to_owned(),
                    provider: target.provider.clone(),
                    kind: PassProcessErrorKind::OversizedOutput,
                    expected_contract: Some(format!(
                        "transform output <= {} bytes",
                        limits.max_stdout_bytes
                    )),
                    actual_contract: Some(format!("observed {} bytes", output_doc.len())),
                    reason: format!(
                        "`{PASS_TRANSFORM_VERB}` output exceeded {} byte ceiling (observed {} bytes)",
                        limits.max_stdout_bytes,
                        output_doc.len()
                    ),
                    refusals: Vec::new(),
                    stderr_lines: Vec::new(),
                    status: exit_status::DATA_ERROR,
                });
            }
            decode_candidate_stdout(
                target.stage_index,
                target.requested_pass,
                target.provider,
                &output_doc,
                Vec::new(),
            )
        }
        PassOutput::PackageWritten | PassOutput::SealedIr(_) => Err(PassProcessError {
            stage_index: target.stage_index,
            requested_pass: target.requested_pass.to_owned(),
            provider: target.provider.clone(),
            kind: PassProcessErrorKind::InvalidOutput,
            expected_contract: Some("unit `+++ sexp hir` document or `Unchanged`".to_owned()),
            actual_contract: Some("non-unit pass output".to_owned()),
            reason: "in-process pass returned non-unit output for unit transform".to_owned(),
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            status: exit_status::DATA_ERROR,
        }),
    }
}

fn run_in_process_transform(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    input_document: &str,
    input_artifact: Option<(Option<&str>, &HirArtifact)>,
    limits: TransformLimits,
) -> Result<PassTransformCandidate, PassProcessError> {
    let target = StageTarget {
        stage_index,
        requested_pass,
        provider,
    };
    let Some(pass) = in_process_pass(&provider.path) else {
        return Err(missing_in_process_pass_error(target));
    };
    run_in_process_document_transform(
        target,
        pass,
        input_document,
        input_artifact,
        &PassOptions::default(),
        limits,
    )
}

pub(crate) fn run_external_transform(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    input_document: &str,
    limits: TransformLimits,
) -> Result<PassTransformCandidate, PassProcessError> {
    let mut command = Command::new(&provider.path);
    command
        .env_remove(phase_counts::ENV_VAR)
        .arg(PASS_TRANSFORM_VERB);

    let output = run_bounded_process(
        &mut command,
        &provider.path,
        PASS_TRANSFORM_VERB,
        Some(input_document.as_bytes().to_vec()),
        limits.timeout,
        limits.max_stdout_bytes,
        limits.max_stderr_bytes,
    )
    .map_err(|err| err.into_process_error(stage_index, requested_pass, provider))?;

    let stdout_text = String::from_utf8(output.stdout).map_err(|err| PassProcessError {
        stage_index,
        requested_pass: requested_pass.to_owned(),
        provider: provider.clone(),
        kind: PassProcessErrorKind::InvalidUtf8,
        expected_contract: Some("valid UTF-8 `+++ sexp hir` unit document".to_owned()),
        actual_contract: Some(format!(
            "invalid UTF-8 at byte offset {}",
            err.utf8_error().valid_up_to()
        )),
        reason: format!(
            "`{PASS_TRANSFORM_VERB}` stdout is not valid UTF-8 (invalid byte at offset {})",
            err.utf8_error().valid_up_to()
        ),
        refusals: Vec::new(),
        stderr_lines: output.stderr_lines.clone(),
        status: exit_status::DATA_ERROR,
    })?;

    decode_candidate_stdout(
        stage_index,
        requested_pass,
        provider,
        &stdout_text,
        output.stderr_lines,
    )
}

fn decode_candidate_stdout(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    stdout_text: &str,
    stderr_lines: Vec<String>,
) -> Result<PassTransformCandidate, PassProcessError> {
    let (toml_header, artifact) =
        decode_hir_unit_document(stdout_text).map_err(|reason| PassProcessError {
            stage_index,
            requested_pass: requested_pass.to_owned(),
            provider: provider.clone(),
            kind: PassProcessErrorKind::InvalidOutput,
            expected_contract: Some(
                "one framed `+++ sexp hir` document with valid HIR S-expression".to_owned(),
            ),
            actual_contract: Some(reason.clone()),
            reason,
            refusals: Vec::new(),
            stderr_lines: stderr_lines.clone(),
            status: exit_status::DATA_ERROR,
        })?;

    Ok(PassTransformCandidate {
        toml_header,
        artifact,
        stderr_lines,
        unchanged: false,
    })
}

pub(crate) struct BoundedRead {
    pub(crate) bytes: Vec<u8>,
    pub(crate) truncated: bool,
}

pub(crate) fn read_bounded<R: Read>(
    mut reader: R,
    max_bytes: usize,
    overflow_flag: Option<&Arc<AtomicBool>>,
) -> std::io::Result<BoundedRead> {
    let mut bytes = Vec::new();
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    reader.by_ref().take(limit).read_to_end(&mut bytes)?;
    let truncated = bytes.len() > max_bytes;
    if truncated && let Some(flag) = overflow_flag {
        flag.store(true, Ordering::Release);
    }
    Ok(BoundedRead { bytes, truncated })
}

pub(crate) struct BoundedProcessOutput {
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr_lines: Vec<String>,
}

pub(crate) enum BoundedProcessError {
    SpawnFailed {
        reason: String,
    },
    Timeout {
        timeout: Duration,
    },
    OversizedStdout {
        limit_bytes: usize,
        observed_bytes: usize,
    },
    StderrOrExit {
        status: i32,
        refusals: Vec<Refusal>,
        stderr_lines: Vec<String>,
        reason: String,
    },
}

impl BoundedProcessError {
    fn into_process_error(
        self,
        stage_index: usize,
        requested_pass: &str,
        provider: &PassProviderIdentity,
    ) -> PassProcessError {
        match self {
            Self::SpawnFailed { reason } => PassProcessError {
                stage_index,
                requested_pass: requested_pass.to_owned(),
                provider: provider.clone(),
                kind: PassProcessErrorKind::SpawnFailed,
                expected_contract: Some("executable pass binary".to_owned()),
                actual_contract: Some(reason.clone()),
                reason,
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::UNAVAILABLE,
            },
            Self::Timeout { timeout } => PassProcessError {
                stage_index,
                requested_pass: requested_pass.to_owned(),
                provider: provider.clone(),
                kind: PassProcessErrorKind::Timeout,
                expected_contract: Some(format!(
                    "`{PASS_TRANSFORM_VERB}` completion within {}ms",
                    timeout.as_millis()
                )),
                actual_contract: Some(format!("timed out after {}ms", timeout.as_millis())),
                reason: format!(
                    "`{PASS_TRANSFORM_VERB}` timed out after {}ms",
                    timeout.as_millis()
                ),
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::UNAVAILABLE,
            },
            Self::OversizedStdout {
                limit_bytes,
                observed_bytes,
            } => PassProcessError {
                stage_index,
                requested_pass: requested_pass.to_owned(),
                provider: provider.clone(),
                kind: PassProcessErrorKind::OversizedOutput,
                expected_contract: Some(format!("transform stdout <= {limit_bytes} bytes")),
                actual_contract: Some(format!("observed >= {observed_bytes} bytes")),
                reason: format!(
                    "`{PASS_TRANSFORM_VERB}` stdout exceeded {limit_bytes} byte ceiling (observed >= {observed_bytes} bytes)"
                ),
                refusals: Vec::new(),
                stderr_lines: Vec::new(),
                status: exit_status::DATA_ERROR,
            },
            Self::StderrOrExit {
                status,
                refusals,
                stderr_lines,
                reason,
            } => {
                let kind = if refusals.is_empty() {
                    PassProcessErrorKind::ExecutionFailed
                } else {
                    PassProcessErrorKind::Refusal
                };
                let actual_contract = if let Some(first) = refusals.first() {
                    Some(format!("refusal [{}]: {}", first.category, first.message))
                } else {
                    Some(reason.clone())
                };
                PassProcessError {
                    stage_index,
                    requested_pass: requested_pass.to_owned(),
                    provider: provider.clone(),
                    kind,
                    expected_contract: Some(
                        "exit status 0 with one framed `+++ sexp hir` document".to_owned(),
                    ),
                    actual_contract,
                    reason,
                    refusals,
                    stderr_lines,
                    status,
                }
            }
        }
    }
}

pub(crate) fn run_bounded_process(
    command: &mut Command,
    display_path: &Path,
    verb: &str,
    stdin_bytes: Option<Vec<u8>>,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<BoundedProcessOutput, BoundedProcessError> {
    if stdin_bytes.is_some() {
        command.stdin(Stdio::piped());
    } else {
        command.stdin(Stdio::null());
    }
    command.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = command
        .spawn()
        .map_err(|err| BoundedProcessError::SpawnFailed {
            reason: format!("cannot run `{} {verb}`: {err}", display_path.display()),
        })?;

    let stdin_pipe = child.stdin.take();
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let stdin_thread = stdin_bytes.map(|bytes| {
        std::thread::spawn(move || -> std::io::Result<()> {
            if let Some(mut pipe) = stdin_pipe {
                match pipe.write_all(&bytes) {
                    Ok(()) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => {}
                    Err(err) => return Err(err),
                }
                drop(pipe);
            }
            Ok(())
        })
    });

    let stdout_overflow = Arc::new(AtomicBool::new(false));
    let stdout_overflow_reader = Arc::clone(&stdout_overflow);
    let stdout_thread = std::thread::spawn(move || -> std::io::Result<BoundedRead> {
        match stdout_pipe {
            Some(pipe) => read_bounded(pipe, max_stdout_bytes, Some(&stdout_overflow_reader)),
            None => Ok(BoundedRead {
                bytes: Vec::new(),
                truncated: false,
            }),
        }
    });
    let stderr_thread = std::thread::spawn(move || -> std::io::Result<BoundedRead> {
        match stderr_pipe {
            Some(pipe) => read_bounded(pipe, max_stderr_bytes, None),
            None => Ok(BoundedRead {
                bytes: Vec::new(),
                truncated: false,
            }),
        }
    });

    let deadline = Instant::now().checked_add(timeout);
    let mut pause = Duration::from_millis(1);
    let mut timed_out = false;
    let mut stdout_overflowed = false;

    let wait_result = loop {
        if stdout_overflow.load(Ordering::Acquire) {
            stdout_overflowed = true;
            drop(child.kill());
            break child.wait();
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => {
                if deadline.is_some_and(|limit| Instant::now() >= limit) {
                    timed_out = true;
                    drop(child.kill());
                    break child.wait();
                }
                std::thread::sleep(pause);
                pause = (pause * 2).min(Duration::from_millis(10));
            }
            Err(err) => {
                drop(child.kill());
                drop(child.wait());
                break Err(err);
            }
        }
    };

    if timed_out {
        drop(wait_result);
        if let Some(handle) = stdin_thread {
            drop(handle.join());
        }
        return Err(BoundedProcessError::Timeout { timeout });
    }

    let stdout_read = stdout_thread
        .join()
        .map_err(|_| BoundedProcessError::SpawnFailed {
            reason: format!("{verb} stdout reader thread panicked"),
        })?
        .map_err(|err| BoundedProcessError::SpawnFailed {
            reason: format!("cannot read {verb} stdout: {err}"),
        })?;

    if stdout_overflowed || stdout_read.truncated {
        drop(wait_result);
        if let Some(handle) = stdin_thread {
            drop(handle.join());
        }
        return Err(BoundedProcessError::OversizedStdout {
            limit_bytes: max_stdout_bytes,
            observed_bytes: stdout_read.bytes.len(),
        });
    }

    let mut stderr_read = stderr_thread
        .join()
        .map_err(|_| BoundedProcessError::SpawnFailed {
            reason: format!("{verb} stderr reader thread panicked"),
        })?
        .map_err(|err| BoundedProcessError::SpawnFailed {
            reason: format!("cannot read {verb} stderr: {err}"),
        })?;

    let stdin_result = match stdin_thread {
        Some(handle) => Some(
            handle
                .join()
                .map_err(|_| BoundedProcessError::SpawnFailed {
                    reason: format!("{verb} stdin writer thread panicked"),
                })?,
        ),
        None => None,
    };

    let exit_status = wait_result.map_err(|err| BoundedProcessError::SpawnFailed {
        reason: format!("cannot wait for `{} {verb}`: {err}", display_path.display()),
    })?;

    if stderr_read.truncated {
        stderr_read.bytes.truncate(max_stderr_bytes);
    }
    let stderr_text = String::from_utf8_lossy(&stderr_read.bytes);
    let (refusals, stderr_lines) = parse_refusals(&stderr_text);
    let malformed_refusal = has_malformed_refusal_json(&stderr_text);

    if !exit_status.success() || !refusals.is_empty() || malformed_refusal {
        let status = plugin_exit_failure_status(exit_status.code());
        let reason = format_stderr_failure_reason(
            display_path,
            verb,
            exit_status.code(),
            status,
            &refusals,
            &stderr_lines,
            malformed_refusal,
        );
        return Err(BoundedProcessError::StderrOrExit {
            status,
            refusals,
            stderr_lines,
            reason,
        });
    }

    if let Some(Err(err)) = stdin_result {
        return Err(BoundedProcessError::SpawnFailed {
            reason: format!(
                "cannot write `{}` {verb} stdin: {err}",
                display_path.display()
            ),
        });
    }

    Ok(BoundedProcessOutput {
        stdout: stdout_read.bytes,
        stderr_lines,
    })
}

pub(crate) fn has_malformed_refusal_json(stderr: &str) -> bool {
    for line in stderr.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (refusals, _) = parse_refusals(trimmed);
        if !refusals.is_empty() {
            continue;
        }
        let malformed = serde_json::from_str::<serde_json::Value>(trimmed)
            .ok()
            .is_some_and(|value| match value.get("kind") {
                Some(kind) => match kind.as_str() {
                    Some(kind) => kind.is_empty() || matches!(kind, "refusal" | "target_refusal"),
                    None => value.get("category").is_some() && value.get("message").is_some(),
                },
                None => value.get("category").is_some() && value.get("message").is_some(),
            });
        if malformed {
            return true;
        }
    }
    false
}

pub(crate) fn format_stderr_failure_reason(
    path: &Path,
    verb: &str,
    exit_code: Option<i32>,
    mapped_status: i32,
    refusals: &[Refusal],
    stderr_lines: &[String],
    malformed_refusal: bool,
) -> String {
    if let Some(first) = refusals.first() {
        return format!(
            "`{} {verb}` refused: [{}] {}",
            path.display(),
            first.category,
            first.message
        );
    }
    if malformed_refusal {
        return format!(
            "`{} {verb}` emitted malformed refusal record",
            path.display()
        );
    }
    if let Some(first_line) = stderr_lines.first() {
        let code_text =
            exit_code.map_or_else(|| "signal".to_owned(), |code| format!("exit code {code}"));
        let snippet = truncate_utf8_snippet(first_line, 200);
        return format!(
            "`{} {verb}` failed ({code_text}): {snippet}",
            path.display()
        );
    }
    let code_text = exit_code.map_or_else(
        || format!("signal, status {mapped_status}"),
        |code| format!("exit code {code}"),
    );
    format!("`{} {verb}` failed ({code_text})", path.display())
}

fn truncate_utf8_snippet(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

#[cfg(test)]
#[path = "pass_process_test.rs"]
mod tests;
