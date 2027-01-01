//! Isolated package-mode external HIR pass transport and confinement boundary.
//!
//! Invokes a resolved package-aware HIR pass provider once per stage occurrence
//! using an invocation-owned temporary staging workspace (`<staging>/input/` and
//! `<staging>/output/`):
//! - Stages only the `EmitterPackage` v1 `package.json` layout and framed
//!   `+++ sexp hir` module documents into `<staging>/input/` without ever exposing
//!   original source directories or IR cache directories.
//! - Executes external pass executables directly via `Command::new` as
//!   `transform --package <input-dir> --out-dir <output-dir>` with
//!   `phase_counts::ENV_VAR` removed and bounded stdout/stderr/timeout via
//!   [`super::pass_process::run_bounded_process`].
//! - Detects any modification, addition, deletion, or symlink replacement inside
//!   `<staging>/input/` after the pass returns.
//! - Strictly validates `<staging>/output/` before opening or reading any module
//!   documents (non-symlink `package.json`, no symlinks anywhere under output,
//!   canonical prefix confinement, safe relative paths, no unexpected extra files
//!   or subdirectories, bounded per-file and total byte ceilings, strict UTF-8,
//!   and single `+++ sexp hir` framing).
//! - Validates the complete candidate generation atomically through D1
//!   ([`radix_hir_fhir::pass_package::validate_pass_package_documents`]) with
//!   [`ExternalDefinitionMap`] and [`PassStageContext`] before discarding staging
//!   and returning [`ValidatedPassPackage`].

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use faber_cli::emitter_protocol::faber_emitter_api::{PassOutput, PassRequest};
use faber_cli::emitter_protocol::{
    Failure, PASS_TRANSFORM_VERB, PassProviderIdentity, PassStageFailure, PassStageFailureKind,
    Refusal, in_process_pass, parse_refusals, plugin_exit_failure_status,
};
use faber_cli::exit_status;
use handroll::Sha256;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::pass_package::{
    PassPackageError, ValidatedPassPackage, validate_pass_package_artifacts,
    validate_pass_package_documents,
};
use radix_hir_fhir::{ExternalDefinitionMap, HirArtifact, PassStageContext};

use super::pass_plan::{PlannedPassStage, ResolvedPassProvider};
use super::pass_process::{
    BoundedProcessError, TransformLimits, encode_hir_unit_document, format_stderr_failure_reason,
    has_malformed_refusal_json, read_bounded, run_bounded_process, validate_and_extract_hir_unit,
};
use super::phase_counts;

/// Filename of the `EmitterPackage` v1 manifest inside staging directories.
pub const PACKAGE_MANIFEST_FILE_NAME: &str = "package.json";

/// Default maximum byte count accepted for `<output-dir>/package.json`.
pub const DEFAULT_MAX_PACKAGE_MANIFEST_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum byte count accepted for one module output document.
pub const DEFAULT_MAX_MODULE_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum total byte count accepted across all module output documents.
pub const DEFAULT_MAX_TOTAL_PACKAGE_BYTES: usize = 128 * 1024 * 1024;

/// Bounded I/O, size, and timeout limits for one package-mode HIR pass invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackageTransformLimits {
    /// Subprocess timeout, stdout cap, and stderr cap.
    pub process: TransformLimits,
    /// Maximum bytes allowed for `<output-dir>/package.json`.
    pub max_manifest_bytes: usize,
    /// Maximum bytes allowed for any single module output document.
    pub max_module_document_bytes: usize,
    /// Maximum total bytes allowed across all module output documents.
    pub max_total_package_bytes: usize,
}

impl Default for PackageTransformLimits {
    fn default() -> Self {
        Self {
            process: TransformLimits::default(),
            max_manifest_bytes: DEFAULT_MAX_PACKAGE_MANIFEST_BYTES,
            max_module_document_bytes: DEFAULT_MAX_MODULE_DOCUMENT_BYTES,
            max_total_package_bytes: DEFAULT_MAX_TOTAL_PACKAGE_BYTES,
        }
    }
}

/// Failure category returned by package-mode HIR pass transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassPackageTransportErrorKind {
    /// Caller-supplied package, units, or provider capability cannot run package transport.
    InvalidInput,
    /// Failed to create or populate the isolated staging workspace.
    StagingFailed,
    /// Pass executable could not be spawned, linked pass was missing, or I/O thread failed.
    SpawnFailed,
    /// Subprocess exceeded the configured `transform` wall-clock timeout.
    Timeout,
    /// Subprocess stdout or staged output files exceeded configured byte ceilings.
    OversizedOutput,
    /// Subprocess stdout, `package.json`, or a module output document was not valid UTF-8.
    InvalidUtf8,
    /// Provider emitted structured refusal record(s) on stderr.
    Refusal,
    /// Provider exited non-zero, terminated by signal, or emitted malformed refusal JSON.
    ExecutionFailed,
    /// Pass mutated, added, deleted, or replaced files inside `<input-dir>`.
    InputClobbered,
    /// Output directory failed confinement, symlink, completeness, extra-file, or framing checks.
    InvalidOutputLayout,
    /// Complete candidate package failed D1 [`radix_hir_fhir::pass_package`] validation.
    ValidationRejected,
}

/// Stage-attributed error returned when running one package-mode HIR pass `transform` stage.
///
/// Human-readable messages include the one-based stage number (`stage_index + 1`) and exact
/// pass name while omitting raw HIR or source bodies.
#[derive(Debug)]
pub struct PassPackageTransportError {
    /// Zero-based stage index in the pass pipeline.
    pub stage_index: usize,
    /// Exact pass name requested for this stage.
    pub requested_pass: String,
    /// Selected pass provider identity.
    pub provider: PassProviderIdentity,
    /// Failure category.
    pub kind: PassPackageTransportErrorKind,
    /// Expected contract or layout requirement, when applicable.
    pub expected_contract: Option<String>,
    /// Actual observed outcome summary, when applicable.
    pub actual_contract: Option<String>,
    /// Concise failure explanation (without raw HIR or source text).
    pub reason: String,
    /// Structured refusal records parsed from stderr.
    pub refusals: Vec<Refusal>,
    /// Verbatim non-refusal stderr lines captured from the provider (bounded).
    pub stderr_lines: Vec<String>,
    /// Underlying D1 package validation failure, when `kind` is `ValidationRejected`.
    pub package_error: Option<Box<PassPackageError>>,
    /// Protocol `sysexits.h`-style exit status class (`exit_status::*`).
    pub status: i32,
}

impl PassPackageTransportError {
    /// Convert this transport error into a [`PassStageFailure`] for pipeline reporting.
    #[must_use]
    pub fn into_stage_failure(self) -> PassStageFailure {
        let one_based = self.stage_index.saturating_add(1);
        let kind = match self.kind {
            PassPackageTransportErrorKind::Refusal => PassStageFailureKind::Refusal,
            PassPackageTransportErrorKind::OversizedOutput
            | PassPackageTransportErrorKind::InvalidUtf8
            | PassPackageTransportErrorKind::InvalidOutputLayout
            | PassPackageTransportErrorKind::ValidationRejected => {
                PassStageFailureKind::InvalidOutput
            }
            PassPackageTransportErrorKind::InvalidInput
            | PassPackageTransportErrorKind::StagingFailed
            | PassPackageTransportErrorKind::SpawnFailed
            | PassPackageTransportErrorKind::Timeout
            | PassPackageTransportErrorKind::ExecutionFailed
            | PassPackageTransportErrorKind::InputClobbered => {
                PassStageFailureKind::ExecutionFailed
            }
        };
        let reason = match self.kind {
            PassPackageTransportErrorKind::Refusal => {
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

    /// Convert this transport error into the shared protocol [`Failure`].
    #[must_use]
    pub fn to_failure(&self) -> Failure {
        if let Some(first) = self.refusals.first() {
            return Failure::refusal(self.status, first);
        }
        Failure::new(self.status, self.to_string())
    }
}

impl fmt::Display for PassPackageTransportError {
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

impl Error for PassPackageTransportError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.package_error
            .as_ref()
            .map(|err| err.as_ref() as &(dyn Error + 'static))
    }
}

/// Validated candidate package output returned by one package-mode HIR pass invocation.
pub struct PassPackageTransformResult {
    /// Atomically validated package generation produced by D1 [`validate_pass_package_documents`].
    pub validated: ValidatedPassPackage,
    /// Bounded non-refusal stderr lines emitted by the pass on exit 0.
    pub stderr_lines: Vec<String>,
    /// Whether an in-process pass short-circuited via `PassOutput::Unchanged`.
    pub unchanged: bool,
}

impl fmt::Debug for PassPackageTransformResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PassPackageTransformResult")
            .field("validated", &self.validated)
            .field("stderr_lines", &self.stderr_lines)
            .field("unchanged", &self.unchanged)
            .finish()
    }
}

/// Validate a serialized `EmitterPackage` v1 JSON value against [`EmitterPackage::validate`]
/// and render it as compact JSON.
pub(crate) fn validate_and_serialize_package_manifest(
    metadata: &serde_json::Value,
) -> Result<String, String> {
    let envelope: EmitterPackage =
        serde_json::from_value(metadata.clone()).map_err(|err| err.to_string())?;
    envelope.validate()?;
    Ok(metadata.to_string())
}

pub(super) fn emitter_package_to_json_value(package: &EmitterPackage) -> serde_json::Value {
    let modules: Vec<serde_json::Value> = package
        .modules
        .iter()
        .map(|module| {
            let imports: Vec<serde_json::Value> = module
                .imports
                .iter()
                .map(|edge| {
                    serde_json::json!({
                        "binding": edge.binding,
                        "source": edge.source,
                    })
                })
                .collect();
            let providers: Vec<serde_json::Value> = module
                .providers
                .iter()
                .map(|prov| {
                    serde_json::json!({
                        "binding": prov.binding,
                        "selective": prov.selective,
                        "provider": prov.provider,
                        "module": prov.module,
                        "visibility": prov.visibility,
                    })
                })
                .collect();
            let mut record = serde_json::json!({
                "source": module.source,
                "segments": module.segments,
                "document": module.document,
                "imports": imports,
                "providers": providers,
                "kind": module.kind,
            });
            if let Some(digest) = &module.module_digest {
                record["module_digest"] = serde_json::json!(digest);
            }
            if let Some(owner) = &module.owner {
                record["owner"] = serde_json::json!(owner);
            }
            if let Some(unit_id) = &module.unit_id {
                record["unit_id"] = serde_json::json!(unit_id);
            }
            record
        })
        .collect();

    let mut metadata = serde_json::json!({
        "version": package.version,
        "manifest": package.manifest,
        "entry": package.entry,
        "modules": modules,
        "device": package.device,
    });
    if let Some(focus) = &package.test_focus {
        metadata["test_focus"] = serde_json::json!({
            "focused": focus.focused,
            "focused_units": focus.focused_units,
            "total_cases": focus.total_cases,
            "focused_cases": focus.focused_cases,
        });
    }
    metadata
}

/// Execute one planned package-mode HIR pass stage over an immutable checked package.
///
/// Requires `provider.capabilities.supports_package == true`, creates an invocation-owned
/// isolated staging workspace, invokes the provider once, enforces input non-clobber and
/// strict output confinement, validates the candidate generation through D1, and always
/// removes all staging directories before returning.
///
/// # Errors
///
/// Returns [`PassPackageTransportError`] on capability mismatch, staging failure, spawn
/// failure, timeout, oversized output, invalid UTF-8, refusal, nonzero exit, input clobber,
/// output confinement/layout violation, framing error, or D1 validation rejection.
#[allow(clippy::result_large_err)]
pub fn transform_planned_package_stage(
    stage: &PlannedPassStage,
    provider: &ResolvedPassProvider,
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    limits: PackageTransformLimits,
) -> Result<PassPackageTransformResult, PassPackageTransportError> {
    if !provider.capabilities.supports_package {
        return Err(PassPackageTransportError {
            stage_index: stage.stage_index,
            requested_pass: stage.requested_name.clone(),
            provider: provider.identity.clone(),
            kind: PassPackageTransportErrorKind::InvalidInput,
            expected_contract: Some("supports_package=true".to_owned()),
            actual_contract: Some("supports_package=false".to_owned()),
            reason: format!(
                "pass `{}` does not support package mode",
                provider.identity.name
            ),
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            package_error: None,
            status: exit_status::UNAVAILABLE,
        });
    }
    transform_hir_package(
        stage.stage_index,
        &stage.requested_name,
        &provider.identity,
        previous_package,
        previous_units,
        external_defs,
        limits,
    )
}

/// Execute one resolved package-mode HIR pass provider once over an immutable checked
/// package (`previous_package`, `previous_units`).
///
/// Creates an invocation-owned temporary staging workspace (`<staging>/input/` and
/// `<staging>/output/`) that is unconditionally deleted on drop (success, failure, timeout,
/// or panic). Never exposes any original source directory or IR cache directory.
///
/// # Errors
///
/// Returns [`PassPackageTransportError`] on invalid input package, staging failure, spawn
/// failure, timeout, oversized output, invalid UTF-8, structured refusal, nonzero exit,
/// input clobber, output confinement/layout violation, framing error, or D1 validation error.
#[allow(clippy::result_large_err)]
pub fn transform_hir_package(
    stage_index: usize,
    requested_pass: &str,
    provider: &PassProviderIdentity,
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    limits: PackageTransformLimits,
) -> Result<PassPackageTransformResult, PassPackageTransportError> {
    let ctx = StageTransportCtx {
        stage_index,
        requested_pass,
        provider,
    };

    let staged_input = prepare_staged_input_payload(ctx, previous_package, previous_units)?;
    let staging = PackageStagingWorkspace::create(ctx, &staged_input)?;
    let input_snapshot = capture_directory_snapshot(staging.input_dir())
        .map_err(|reason| ctx.staging_error("snapshot input staging directory", reason))?;

    let stage_context =
        PassStageContext::for_stage(stage_index, requested_pass, provider.to_string());

    if provider.in_process || in_process_pass(&provider.path).is_some() {
        return run_in_process_package_transform(
            ctx,
            &staging,
            &input_snapshot,
            previous_package,
            previous_units,
            external_defs,
            &stage_context,
            limits,
        );
    }

    run_external_package_transform(
        ctx,
        &staging,
        &input_snapshot,
        previous_package,
        previous_units,
        external_defs,
        &stage_context,
        limits,
    )
}

#[derive(Clone, Copy)]
struct StageTransportCtx<'a> {
    stage_index: usize,
    requested_pass: &'a str,
    provider: &'a PassProviderIdentity,
}

impl<'a> StageTransportCtx<'a> {
    fn error(
        self,
        kind: PassPackageTransportErrorKind,
        expected: Option<String>,
        actual: Option<String>,
        reason: impl Into<String>,
        status: i32,
    ) -> PassPackageTransportError {
        PassPackageTransportError {
            stage_index: self.stage_index,
            requested_pass: self.requested_pass.to_owned(),
            provider: self.provider.clone(),
            kind,
            expected_contract: expected,
            actual_contract: actual,
            reason: reason.into(),
            refusals: Vec::new(),
            stderr_lines: Vec::new(),
            package_error: None,
            status,
        }
    }

    fn invalid_input(self, reason: impl Into<String>) -> PassPackageTransportError {
        let reason = reason.into();
        self.error(
            PassPackageTransportErrorKind::InvalidInput,
            Some("valid HIR EmitterPackage v1 and aligned HirArtifact units".to_owned()),
            Some(reason.clone()),
            reason,
            exit_status::DATA_ERROR,
        )
    }

    fn staging_error(self, action: &str, reason: impl Into<String>) -> PassPackageTransportError {
        let reason = reason.into();
        self.error(
            PassPackageTransportErrorKind::StagingFailed,
            Some(format!("clean isolated staging ({action})")),
            Some(reason.clone()),
            format!("failed to {action}: {reason}"),
            exit_status::CANT_CREATE,
        )
    }

    fn output_layout_error(
        self,
        expected: impl Into<String>,
        actual: impl Into<String>,
        reason: impl Into<String>,
        stderr_lines: Vec<String>,
    ) -> PassPackageTransportError {
        PassPackageTransportError {
            stage_index: self.stage_index,
            requested_pass: self.requested_pass.to_owned(),
            provider: self.provider.clone(),
            kind: PassPackageTransportErrorKind::InvalidOutputLayout,
            expected_contract: Some(expected.into()),
            actual_contract: Some(actual.into()),
            reason: reason.into(),
            refusals: Vec::new(),
            stderr_lines,
            package_error: None,
            status: exit_status::DATA_ERROR,
        }
    }

    fn validation_error(
        self,
        err: PassPackageError,
        stderr_lines: Vec<String>,
    ) -> PassPackageTransportError {
        let reason = err.to_string();
        PassPackageTransportError {
            stage_index: self.stage_index,
            requested_pass: self.requested_pass.to_owned(),
            provider: self.provider.clone(),
            kind: PassPackageTransportErrorKind::ValidationRejected,
            expected_contract: Some("D1-valid candidate EmitterPackage generation".to_owned()),
            actual_contract: Some(err.delta_kind.to_owned()),
            reason,
            refusals: Vec::new(),
            stderr_lines,
            package_error: Some(Box::new(err)),
            status: exit_status::DATA_ERROR,
        }
    }
}

struct StagedInputPayload {
    manifest_json: String,
    documents: Vec<(String, String)>,
}

#[allow(clippy::result_large_err)]
fn prepare_staged_input_payload(
    ctx: StageTransportCtx<'_>,
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
) -> Result<StagedInputPayload, PassPackageTransportError> {
    previous_package
        .validate()
        .map_err(|err| ctx.invalid_input(format!("invalid input package envelope: {err}")))?;

    if previous_package.device.is_some() {
        return Err(ctx.invalid_input(
            "HIR package pass transport does not accept non-null `device` metadata",
        ));
    }
    if previous_package.modules.len() != previous_units.len() {
        return Err(ctx.invalid_input(format!(
            "input package declares {} module(s) but supplied {} artifact(s)",
            previous_package.modules.len(),
            previous_units.len()
        )));
    }

    let mut doc_paths = Vec::with_capacity(previous_package.modules.len());
    for module in &previous_package.modules {
        if !is_safe_relative_package_path(&module.document) {
            return Err(ctx.invalid_input(format!(
                "unsafe input module document path `{}`",
                module.document
            )));
        }
        if module.document == PACKAGE_MANIFEST_FILE_NAME {
            return Err(
                ctx.invalid_input("input module document path cannot collide with `package.json`")
            );
        }
        doc_paths.push(module.document.as_str());
    }
    reject_conflicting_document_paths(&doc_paths).map_err(|reason| {
        ctx.invalid_input(format!("conflicting input document layout: {reason}"))
    })?;

    let metadata = emitter_package_to_json_value(previous_package);
    let manifest_json = validate_and_serialize_package_manifest(&metadata)
        .map_err(|err| ctx.invalid_input(format!("cannot serialize input package.json: {err}")))?;

    let mut documents = Vec::with_capacity(previous_units.len());
    for (module, unit) in previous_package.modules.iter().zip(previous_units) {
        let doc = encode_hir_unit_document(None, unit).map_err(|reason| {
            ctx.invalid_input(format!(
                "cannot encode HIR unit for module `{}`: {reason}",
                module.effective_unit_id()
            ))
        })?;
        documents.push((module.document.clone(), doc));
    }

    Ok(StagedInputPayload {
        manifest_json,
        documents,
    })
}

struct PackageStagingWorkspace {
    _root: tempfile::TempDir,
    input_dir: PathBuf,
    output_dir: PathBuf,
    canonical_output_dir: PathBuf,
}

impl PackageStagingWorkspace {
    #[allow(clippy::result_large_err)]
    fn create(
        ctx: StageTransportCtx<'_>,
        payload: &StagedInputPayload,
    ) -> Result<Self, PassPackageTransportError> {
        let root = tempfile::Builder::new()
            .prefix("faber-pass-pkg-")
            .tempdir()
            .map_err(|err| ctx.staging_error("create temp workspace", err.to_string()))?;

        let input_dir = root.path().join("input");
        let output_dir = root.path().join("output");
        fs::create_dir(&input_dir)
            .map_err(|err| ctx.staging_error("create input dir", err.to_string()))?;
        fs::create_dir(&output_dir)
            .map_err(|err| ctx.staging_error("create output dir", err.to_string()))?;

        let canonical_input_dir = fs::canonicalize(&input_dir)
            .map_err(|err| ctx.staging_error("canonicalize input dir", err.to_string()))?;
        let canonical_output_dir = fs::canonicalize(&output_dir)
            .map_err(|err| ctx.staging_error("canonicalize output dir", err.to_string()))?;

        for (rel_path, doc_text) in &payload.documents {
            write_contained_staging_file(
                &input_dir,
                &canonical_input_dir,
                rel_path,
                doc_text.as_bytes(),
            )
            .map_err(|reason| ctx.staging_error("write input document", reason))?;
        }

        write_contained_staging_file(
            &input_dir,
            &canonical_input_dir,
            PACKAGE_MANIFEST_FILE_NAME,
            payload.manifest_json.as_bytes(),
        )
        .map_err(|reason| ctx.staging_error("write input package.json", reason))?;

        Ok(Self {
            _root: root,
            input_dir,
            output_dir,
            canonical_output_dir,
        })
    }

    fn input_dir(&self) -> &Path {
        &self.input_dir
    }

    fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    fn canonical_output_dir(&self) -> &Path {
        &self.canonical_output_dir
    }
}

fn write_contained_staging_file(
    root: &Path,
    canonical_root: &Path,
    rel_path: &str,
    bytes: &[u8],
) -> Result<(), String> {
    let mut current = root.to_path_buf();
    let parts: Vec<&str> = rel_path.split('/').collect();
    if let Some((_file_name, parent_parts)) = parts.split_last() {
        for part in parent_parts {
            current.push(part);
            match fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                        return Err(format!(
                            "staging parent `{}` is not a regular directory",
                            current.display()
                        ));
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    fs::create_dir(&current)
                        .map_err(|e| format!("create dir `{}`: {e}", current.display()))?;
                }
                Err(err) => {
                    return Err(format!("stat dir `{}`: {err}", current.display()));
                }
            }
            let canonical_dir = fs::canonicalize(&current)
                .map_err(|err| format!("canonicalize dir `{}`: {err}", current.display()))?;
            if !canonical_dir.starts_with(canonical_root) {
                return Err(format!(
                    "staging directory `{}` escaped root",
                    current.display()
                ));
            }
        }
    }

    let destination = root.join(rel_path);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&destination)
        .map_err(|err| format!("create `{rel_path}`: {err}"))?;
    file.write_all(bytes)
        .map_err(|err| format!("write `{rel_path}`: {err}"))?;
    file.flush()
        .map_err(|err| format!("flush `{rel_path}`: {err}"))?;
    drop(file);

    let meta =
        fs::symlink_metadata(&destination).map_err(|err| format!("lstat `{rel_path}`: {err}"))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(format!("staged `{rel_path}` is not a regular file"));
    }
    let canonical = fs::canonicalize(&destination)
        .map_err(|err| format!("canonicalize `{rel_path}`: {err}"))?;
    if !canonical.starts_with(canonical_root) {
        return Err(format!("staged `{rel_path}` escaped root"));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileFingerprint {
    byte_len: u64,
    sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectorySnapshot {
    dirs: BTreeSet<String>,
    files: BTreeMap<String, FileFingerprint>,
}

fn capture_directory_snapshot(root: &Path) -> Result<DirectorySnapshot, String> {
    let root_meta = fs::symlink_metadata(root).map_err(|err| format!("lstat input root: {err}"))?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err("input staging root is not a regular directory".to_owned());
    }
    let canonical_root =
        fs::canonicalize(root).map_err(|err| format!("canonicalize input root: {err}"))?;
    let mut dirs = BTreeSet::new();
    let mut files = BTreeMap::new();
    walk_snapshot_dir(root, &canonical_root, "", &mut dirs, &mut files)?;
    Ok(DirectorySnapshot { dirs, files })
}

fn walk_snapshot_dir(
    dir: &Path,
    canonical_root: &Path,
    prefix: &str,
    dirs: &mut BTreeSet<String>,
    files: &mut BTreeMap<String, FileFingerprint>,
) -> Result<(), String> {
    let mut entries = Vec::new();
    let read_dir = fs::read_dir(dir).map_err(|err| format!("read dir `{prefix}`: {err}"))?;
    for entry in read_dir {
        let entry = entry.map_err(|err| format!("read dir entry in `{prefix}`: {err}"))?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| "non-UTF-8 entry name in staging directory".to_owned())?;
        entries.push((name, entry.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path) in entries {
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let meta = fs::symlink_metadata(&path).map_err(|err| format!("lstat `{rel}`: {err}"))?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlink `{rel}` found inside input directory"));
        }
        let canonical =
            fs::canonicalize(&path).map_err(|err| format!("canonicalize `{rel}`: {err}"))?;
        if !canonical.starts_with(canonical_root) {
            return Err(format!("entry `{rel}` escaped input root"));
        }
        if meta.file_type().is_dir() {
            dirs.insert(rel.clone());
            walk_snapshot_dir(&path, canonical_root, &rel, dirs, files)?;
        } else if meta.file_type().is_file() {
            let fingerprint = fingerprint_regular_file(&path, &rel)?;
            files.insert(rel, fingerprint);
        } else {
            return Err(format!("non-regular entry `{rel}` inside input directory"));
        }
    }
    Ok(())
}

fn fingerprint_regular_file(path: &Path, rel: &str) -> Result<FileFingerprint, String> {
    let mut file = open_regular_nofollow(path, rel)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    let mut total = 0u64;
    loop {
        let read = file
            .read(&mut buf)
            .map_err(|err| format!("read `{rel}`: {err}"))?;
        if read == 0 {
            break;
        }
        total = total.saturating_add(read as u64);
        hasher.update(&buf[..read]);
    }
    Ok(FileFingerprint {
        byte_len: total,
        sha256: hasher.finalize_hex(),
    })
}

fn verify_input_not_clobbered(
    ctx: StageTransportCtx<'_>,
    input_dir: &Path,
    expected: &DirectorySnapshot,
    stderr_lines: &[String],
) -> Result<(), PassPackageTransportError> {
    let actual = match capture_directory_snapshot(input_dir) {
        Ok(snapshot) => snapshot,
        Err(detail) => {
            return Err(PassPackageTransportError {
                stage_index: ctx.stage_index,
                requested_pass: ctx.requested_pass.to_owned(),
                provider: ctx.provider.clone(),
                kind: PassPackageTransportErrorKind::InputClobbered,
                expected_contract: Some("unmodified read-only `<input-dir>` snapshot".to_owned()),
                actual_contract: Some(detail.clone()),
                reason: format!("pass clobbered input staging directory: {detail}"),
                refusals: Vec::new(),
                stderr_lines: stderr_lines.to_vec(),
                package_error: None,
                status: exit_status::DATA_ERROR,
            });
        }
    };

    if let Some(detail) = diff_snapshots(expected, &actual) {
        return Err(PassPackageTransportError {
            stage_index: ctx.stage_index,
            requested_pass: ctx.requested_pass.to_owned(),
            provider: ctx.provider.clone(),
            kind: PassPackageTransportErrorKind::InputClobbered,
            expected_contract: Some("unmodified `<input-dir>` contents".to_owned()),
            actual_contract: Some(detail.clone()),
            reason: format!("pass modified `<input-dir>`: {detail}"),
            refusals: Vec::new(),
            stderr_lines: stderr_lines.to_vec(),
            package_error: None,
            status: exit_status::DATA_ERROR,
        });
    }

    Ok(())
}

fn diff_snapshots(expected: &DirectorySnapshot, actual: &DirectorySnapshot) -> Option<String> {
    for dir in &expected.dirs {
        if !actual.dirs.contains(dir) {
            return Some(format!("input directory `{dir}` was removed"));
        }
    }
    for dir in &actual.dirs {
        if !expected.dirs.contains(dir) {
            return Some(format!("unexpected directory `{dir}` created in input"));
        }
    }
    for (path, fp) in &expected.files {
        match actual.files.get(path) {
            None => return Some(format!("input file `{path}` was removed")),
            Some(actual_fp) if actual_fp != fp => {
                return Some(format!("input file `{path}` was modified"));
            }
            Some(_) => {}
        }
    }
    for path in actual.files.keys() {
        if !expected.files.contains_key(path) {
            return Some(format!("unexpected file `{path}` written into input"));
        }
    }
    None
}

#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_arguments)]
fn run_in_process_package_transform(
    ctx: StageTransportCtx<'_>,
    staging: &PackageStagingWorkspace,
    input_snapshot: &DirectorySnapshot,
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage_context: &PassStageContext,
    limits: PackageTransformLimits,
) -> Result<PassPackageTransformResult, PassPackageTransportError> {
    let Some(pass) = in_process_pass(&ctx.provider.path) else {
        return Err(ctx.error(
            PassPackageTransportErrorKind::SpawnFailed,
            Some("registered in-process HIR pass".to_owned()),
            Some(format!("missing `{}`", ctx.provider.path.display())),
            format!(
                "in-process pass `{}` at `{}` is not registered",
                ctx.provider.name,
                ctx.provider.path.display()
            ),
            exit_status::UNAVAILABLE,
        ));
    };

    match pass.transform(PassRequest::package_dir(
        staging.input_dir(),
        staging.output_dir(),
    )) {
        Ok(PassOutput::Unchanged) => {
            verify_input_not_clobbered(ctx, staging.input_dir(), input_snapshot, &[])?;
            let validated = validate_pass_package_artifacts(
                previous_package,
                previous_units,
                previous_package.clone(),
                previous_units.to_vec(),
                external_defs,
                Some(stage_context),
            )
            .map_err(|err| ctx.validation_error(err, Vec::new()))?;
            Ok(PassPackageTransformResult {
                validated,
                stderr_lines: Vec::new(),
                unchanged: true,
            })
        }
        Ok(PassOutput::PackageWritten) => {
            verify_input_not_clobbered(ctx, staging.input_dir(), input_snapshot, &[])?;
            let validated = load_and_validate_output_package(
                ctx,
                staging,
                previous_package,
                previous_units,
                external_defs,
                stage_context,
                limits,
                Vec::new(),
            )?;
            Ok(PassPackageTransformResult {
                validated,
                stderr_lines: Vec::new(),
                unchanged: false,
            })
        }
        Ok(PassOutput::Document(_) | PassOutput::SealedIr(_)) => Err(ctx.output_layout_error(
            "package-dir `PackageWritten` or `Unchanged` response",
            "non-package pass output",
            "in-process pass returned unit/sealed output for package transform",
            Vec::new(),
        )),
        Err(err) => {
            let status = plugin_exit_failure_status(Some(i32::from(err.status())));
            let stderr_bytes = err.to_stderr_bytes();
            let capped_len = stderr_bytes.len().min(limits.process.max_stderr_bytes);
            let stderr_text = String::from_utf8_lossy(&stderr_bytes[..capped_len]);
            let (refusals, stderr_lines) = parse_refusals(&stderr_text);
            let malformed_refusal = has_malformed_refusal_json(&stderr_text);
            let kind = if refusals.is_empty() {
                PassPackageTransportErrorKind::ExecutionFailed
            } else {
                PassPackageTransportErrorKind::Refusal
            };
            let reason = format_stderr_failure_reason(
                &ctx.provider.path,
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
            Err(PassPackageTransportError {
                stage_index: ctx.stage_index,
                requested_pass: ctx.requested_pass.to_owned(),
                provider: ctx.provider.clone(),
                kind,
                expected_contract: Some(
                    "exit status 0 with validated package files in `<out-dir>`".to_owned(),
                ),
                actual_contract,
                reason,
                refusals,
                stderr_lines,
                package_error: None,
                status,
            })
        }
    }
}

#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_arguments)]
fn run_external_package_transform(
    ctx: StageTransportCtx<'_>,
    staging: &PackageStagingWorkspace,
    input_snapshot: &DirectorySnapshot,
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage_context: &PassStageContext,
    limits: PackageTransformLimits,
) -> Result<PassPackageTransformResult, PassPackageTransportError> {
    let mut command = Command::new(&ctx.provider.path);
    command
        .env_remove(phase_counts::ENV_VAR)
        .arg(PASS_TRANSFORM_VERB)
        .arg("--package")
        .arg(staging.input_dir())
        .arg("--out-dir")
        .arg(staging.output_dir());

    let output = run_bounded_process(
        &mut command,
        &ctx.provider.path,
        PASS_TRANSFORM_VERB,
        None,
        limits.process.timeout,
        limits.process.max_stdout_bytes,
        limits.process.max_stderr_bytes,
    )
    .map_err(|err| bounded_error_to_transport(ctx, err))?;

    verify_input_not_clobbered(
        ctx,
        staging.input_dir(),
        input_snapshot,
        &output.stderr_lines,
    )?;

    let validated = load_and_validate_output_package(
        ctx,
        staging,
        previous_package,
        previous_units,
        external_defs,
        stage_context,
        limits,
        output.stderr_lines.clone(),
    )?;

    Ok(PassPackageTransformResult {
        validated,
        stderr_lines: output.stderr_lines,
        unchanged: false,
    })
}

fn bounded_error_to_transport(
    ctx: StageTransportCtx<'_>,
    err: BoundedProcessError,
) -> PassPackageTransportError {
    match err {
        BoundedProcessError::SpawnFailed { reason } => ctx.error(
            PassPackageTransportErrorKind::SpawnFailed,
            Some("executable package pass binary".to_owned()),
            Some(reason.clone()),
            reason,
            exit_status::UNAVAILABLE,
        ),
        BoundedProcessError::Timeout { timeout } => ctx.error(
            PassPackageTransportErrorKind::Timeout,
            Some(format!(
                "`{PASS_TRANSFORM_VERB}` completion within {}ms",
                timeout.as_millis()
            )),
            Some(format!("timed out after {}ms", timeout.as_millis())),
            format!(
                "`{PASS_TRANSFORM_VERB}` timed out after {}ms",
                timeout.as_millis()
            ),
            exit_status::UNAVAILABLE,
        ),
        BoundedProcessError::OversizedStdout {
            limit_bytes,
            observed_bytes,
        } => ctx.error(
            PassPackageTransportErrorKind::OversizedOutput,
            Some(format!("transform stdout <= {limit_bytes} bytes")),
            Some(format!("observed >= {observed_bytes} bytes")),
            format!(
                "`{PASS_TRANSFORM_VERB}` stdout exceeded {limit_bytes} byte ceiling (observed >= {observed_bytes} bytes)"
            ),
            exit_status::DATA_ERROR,
        ),
        BoundedProcessError::StderrOrExit {
            status,
            refusals,
            stderr_lines,
            reason,
        } => {
            let kind = if refusals.is_empty() {
                PassPackageTransportErrorKind::ExecutionFailed
            } else {
                PassPackageTransportErrorKind::Refusal
            };
            let actual_contract = if let Some(first) = refusals.first() {
                Some(format!("refusal [{}]: {}", first.category, first.message))
            } else {
                Some(reason.clone())
            };
            PassPackageTransportError {
                stage_index: ctx.stage_index,
                requested_pass: ctx.requested_pass.to_owned(),
                provider: ctx.provider.clone(),
                kind,
                expected_contract: Some(
                    "exit status 0 with validated package files in `<out-dir>`".to_owned(),
                ),
                actual_contract,
                reason,
                refusals,
                stderr_lines,
                package_error: None,
                status,
            }
        }
    }
}

struct ScannedOutputTree {
    dirs: BTreeSet<String>,
    files: BTreeMap<String, u64>,
}

#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_arguments)]
fn load_and_validate_output_package(
    ctx: StageTransportCtx<'_>,
    staging: &PackageStagingWorkspace,
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage_context: &PassStageContext,
    limits: PackageTransformLimits,
    stderr_lines: Vec<String>,
) -> Result<ValidatedPassPackage, PassPackageTransportError> {
    let output_dir = staging.output_dir();
    let canonical_output = staging.canonical_output_dir();

    // Step 1: Strictly inspect the entire output directory tree BEFORE opening any files.
    let scanned = scan_output_tree(output_dir, canonical_output).map_err(|detail| {
        ctx.output_layout_error(
            "confined non-symlink files inside `<out-dir>`",
            detail.clone(),
            detail,
            stderr_lines.clone(),
        )
    })?;

    let Some(&manifest_len) = scanned.files.get(PACKAGE_MANIFEST_FILE_NAME) else {
        return Err(ctx.output_layout_error(
            "regular non-symlink `package.json` in `<out-dir>`",
            "missing `package.json`",
            "pass output directory is missing `package.json`",
            stderr_lines,
        ));
    };

    if manifest_len > limits.max_manifest_bytes as u64 {
        return Err(PassPackageTransportError {
            stage_index: ctx.stage_index,
            requested_pass: ctx.requested_pass.to_owned(),
            provider: ctx.provider.clone(),
            kind: PassPackageTransportErrorKind::OversizedOutput,
            expected_contract: Some(format!(
                "`package.json` <= {} bytes",
                limits.max_manifest_bytes
            )),
            actual_contract: Some(format!("observed {manifest_len} bytes")),
            reason: format!(
                "pass output `package.json` exceeded {} byte ceiling ({manifest_len} bytes)",
                limits.max_manifest_bytes
            ),
            refusals: Vec::new(),
            stderr_lines,
            package_error: None,
            status: exit_status::DATA_ERROR,
        });
    }

    // Step 2: Safely open and decode `package.json`.
    let manifest_text = read_confined_utf8_file(
        ctx,
        output_dir,
        canonical_output,
        PACKAGE_MANIFEST_FILE_NAME,
        limits.max_manifest_bytes,
        &stderr_lines,
    )?;

    let candidate_package: EmitterPackage =
        serde_json::from_str(&manifest_text).map_err(|err| {
            ctx.output_layout_error(
                "valid `EmitterPackage` v1 `package.json`",
                format!("malformed JSON: {err}"),
                format!("invalid pass output `package.json`: {err}"),
                stderr_lines.clone(),
            )
        })?;

    if candidate_package.version != 1 {
        return Err(ctx.output_layout_error(
            "EmitterPackage version 1",
            format!("version {}", candidate_package.version),
            format!(
                "unsupported pass output package version {}",
                candidate_package.version
            ),
            stderr_lines,
        ));
    }

    if candidate_package.device.is_some() {
        return Err(ctx.output_layout_error(
            "device = null for HIR package pass output",
            "non-null `device`",
            "pass output `package.json` must not declare a `device` document",
            stderr_lines,
        ));
    }

    // Step 3: Validate every declared document path, completeness, confinement, extra files/dirs,
    // and bounded size ceilings BEFORE opening any module document file.
    let mut expected_files = BTreeSet::new();
    expected_files.insert(PACKAGE_MANIFEST_FILE_NAME.to_owned());
    let mut expected_dirs = BTreeSet::new();
    let mut unique_module_docs = BTreeSet::new();

    for module in &candidate_package.modules {
        if !is_safe_relative_package_path(&module.document) {
            return Err(ctx.output_layout_error(
                "safe relative POSIX `document` path inside `<out-dir>`",
                module.document.clone(),
                format!(
                    "pass output `package.json` declared unsafe document path `{}`",
                    module.document
                ),
                stderr_lines,
            ));
        }
        if module.document == PACKAGE_MANIFEST_FILE_NAME {
            return Err(ctx.output_layout_error(
                "module document path distinct from `package.json`",
                PACKAGE_MANIFEST_FILE_NAME,
                "pass output module document path cannot be `package.json`",
                stderr_lines,
            ));
        }
        if !scanned.files.contains_key(&module.document) {
            return Err(ctx.output_layout_error(
                format!("existing regular file for `{}`", module.document),
                format!("missing `{}`", module.document),
                format!(
                    "pass output directory is missing declared module document `{}`",
                    module.document
                ),
                stderr_lines,
            ));
        }
        verify_contained_file_entry(output_dir, canonical_output, &module.document).map_err(
            |detail| {
                ctx.output_layout_error(
                    format!("confined non-symlink file `{}`", module.document),
                    detail.clone(),
                    detail,
                    stderr_lines.clone(),
                )
            },
        )?;
        record_ancestor_dirs(&module.document, &mut expected_dirs);
        expected_files.insert(module.document.clone());
        unique_module_docs.insert(module.document.clone());
    }

    for actual_file in scanned.files.keys() {
        if !expected_files.contains(actual_file) {
            return Err(ctx.output_layout_error(
                "only `package.json` and declared module documents in `<out-dir>`",
                format!("unexpected extra file `{actual_file}`"),
                format!("unexpected extra file `{actual_file}` left in pass output directory"),
                stderr_lines,
            ));
        }
    }

    for actual_dir in &scanned.dirs {
        if !expected_dirs.contains(actual_dir) {
            return Err(ctx.output_layout_error(
                "no unexpected subdirectories in `<out-dir>`",
                format!("unexpected subdirectory `{actual_dir}`"),
                format!("unexpected subdirectory `{actual_dir}` left in pass output directory"),
                stderr_lines,
            ));
        }
    }

    let mut total_bytes = 0u64;
    for doc_path in &unique_module_docs {
        let size = scanned.files.get(doc_path).copied().unwrap_or(0);
        if size > limits.max_module_document_bytes as u64 {
            return Err(PassPackageTransportError {
                stage_index: ctx.stage_index,
                requested_pass: ctx.requested_pass.to_owned(),
                provider: ctx.provider.clone(),
                kind: PassPackageTransportErrorKind::OversizedOutput,
                expected_contract: Some(format!(
                    "module document <= {} bytes",
                    limits.max_module_document_bytes
                )),
                actual_contract: Some(format!("`{doc_path}` is {size} bytes")),
                reason: format!(
                    "pass output document `{doc_path}` exceeded {} byte ceiling ({size} bytes)",
                    limits.max_module_document_bytes
                ),
                refusals: Vec::new(),
                stderr_lines,
                package_error: None,
                status: exit_status::DATA_ERROR,
            });
        }
        total_bytes = total_bytes.saturating_add(size);
        if total_bytes > limits.max_total_package_bytes as u64 {
            return Err(PassPackageTransportError {
                stage_index: ctx.stage_index,
                requested_pass: ctx.requested_pass.to_owned(),
                provider: ctx.provider.clone(),
                kind: PassPackageTransportErrorKind::OversizedOutput,
                expected_contract: Some(format!(
                    "total package documents <= {} bytes",
                    limits.max_total_package_bytes
                )),
                actual_contract: Some(format!("observed >= {total_bytes} bytes")),
                reason: format!(
                    "pass output total document bytes exceeded {} byte ceiling",
                    limits.max_total_package_bytes
                ),
                refusals: Vec::new(),
                stderr_lines,
                package_error: None,
                status: exit_status::DATA_ERROR,
            });
        }
    }

    // Step 4: Bounded read, strict UTF-8 check, and single `+++ sexp hir` framing validation.
    let mut loaded_docs = BTreeMap::new();
    for doc_path in &unique_module_docs {
        let text = read_confined_utf8_file(
            ctx,
            output_dir,
            canonical_output,
            doc_path,
            limits.max_module_document_bytes,
            &stderr_lines,
        )?;
        validate_and_extract_hir_unit(&text).map_err(|reason| {
            ctx.output_layout_error(
                "one framed `+++ sexp hir` unit document",
                reason.clone(),
                format!("invalid HIR document framing in `{doc_path}`: {reason}"),
                stderr_lines.clone(),
            )
        })?;
        loaded_docs.insert(doc_path.clone(), text);
    }

    let doc_refs: Vec<&str> = candidate_package
        .modules
        .iter()
        .filter_map(|module| loaded_docs.get(&module.document).map(String::as_str))
        .collect();
    if doc_refs.len() != candidate_package.modules.len() {
        return Err(ctx.output_layout_error(
            "loaded document for every declared module",
            "missing loaded document",
            "internal document lookup mismatch in pass output",
            stderr_lines,
        ));
    }

    // Step 5: Atomic D1 validation over the complete candidate generation.
    validate_pass_package_documents(
        previous_package,
        previous_units,
        candidate_package,
        doc_refs,
        external_defs,
        Some(stage_context),
    )
    .map_err(|err| ctx.validation_error(err, stderr_lines))
}

fn scan_output_tree(root: &Path, canonical_root: &Path) -> Result<ScannedOutputTree, String> {
    let root_meta =
        fs::symlink_metadata(root).map_err(|err| format!("lstat output root: {err}"))?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err("output root is a symlink or not a regular directory".to_owned());
    }
    let actual_root =
        fs::canonicalize(root).map_err(|err| format!("canonicalize output root: {err}"))?;
    if actual_root != canonical_root {
        return Err("output root canonical path mismatch".to_owned());
    }

    let mut dirs = BTreeSet::new();
    let mut files = BTreeMap::new();
    walk_output_dir(root, canonical_root, "", &mut dirs, &mut files)?;
    Ok(ScannedOutputTree { dirs, files })
}

fn walk_output_dir(
    dir: &Path,
    canonical_root: &Path,
    prefix: &str,
    dirs: &mut BTreeSet<String>,
    files: &mut BTreeMap<String, u64>,
) -> Result<(), String> {
    let mut entries = Vec::new();
    let read_dir = fs::read_dir(dir).map_err(|err| format!("read output dir `{prefix}`: {err}"))?;
    for entry in read_dir {
        let entry = entry.map_err(|err| format!("read output entry in `{prefix}`: {err}"))?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| "non-UTF-8 entry name in output directory".to_owned())?;
        entries.push((name, entry.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path) in entries {
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let meta = fs::symlink_metadata(&path).map_err(|err| format!("lstat `{rel}`: {err}"))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "symlink `{rel}` is forbidden inside output directory"
            ));
        }
        let canonical =
            fs::canonicalize(&path).map_err(|err| format!("canonicalize `{rel}`: {err}"))?;
        let expected_canonical = canonical_root.join(&rel);
        if !canonical.starts_with(canonical_root) || canonical != expected_canonical {
            return Err(format!(
                "output entry `{rel}` escaped output directory root"
            ));
        }
        if meta.file_type().is_dir() {
            dirs.insert(rel.clone());
            walk_output_dir(&path, canonical_root, &rel, dirs, files)?;
        } else if meta.file_type().is_file() {
            files.insert(rel, meta.len());
        } else {
            return Err(format!(
                "non-regular entry `{rel}` is forbidden inside output directory"
            ));
        }
    }
    Ok(())
}

fn verify_contained_file_entry(
    root: &Path,
    canonical_root: &Path,
    rel_path: &str,
) -> Result<(), String> {
    let mut current = root.to_path_buf();
    let parts: Vec<&str> = rel_path.split('/').collect();
    if let Some((_file_name, parent_parts)) = parts.split_last() {
        for part in parent_parts {
            current.push(part);
            let meta = fs::symlink_metadata(&current)
                .map_err(|err| format!("lstat parent `{}`: {err}", current.display()))?;
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(format!(
                    "intermediate directory `{}` is a symlink or non-directory",
                    current.display()
                ));
            }
            let canonical_dir = fs::canonicalize(&current)
                .map_err(|err| format!("canonicalize parent `{}`: {err}", current.display()))?;
            if !canonical_dir.starts_with(canonical_root) {
                return Err(format!(
                    "intermediate directory `{}` escaped output root",
                    current.display()
                ));
            }
        }
    }

    let file_path = root.join(rel_path);
    let meta =
        fs::symlink_metadata(&file_path).map_err(|err| format!("lstat `{rel_path}`: {err}"))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(format!("`{rel_path}` is a symlink or not a regular file"));
    }
    let canonical_file =
        fs::canonicalize(&file_path).map_err(|err| format!("canonicalize `{rel_path}`: {err}"))?;
    let expected_canonical = canonical_root.join(rel_path);
    if !canonical_file.starts_with(canonical_root) || canonical_file != expected_canonical {
        return Err(format!("`{rel_path}` escaped output root"));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn read_confined_utf8_file(
    ctx: StageTransportCtx<'_>,
    root: &Path,
    canonical_root: &Path,
    rel_path: &str,
    max_bytes: usize,
    stderr_lines: &[String],
) -> Result<String, PassPackageTransportError> {
    verify_contained_file_entry(root, canonical_root, rel_path).map_err(|detail| {
        ctx.output_layout_error(
            format!("confined non-symlink file `{rel_path}`"),
            detail.clone(),
            detail,
            stderr_lines.to_vec(),
        )
    })?;

    let full_path = root.join(rel_path);
    let file = open_regular_nofollow(&full_path, rel_path).map_err(|detail| {
        ctx.output_layout_error(
            format!("regular non-symlink file `{rel_path}`"),
            detail.clone(),
            detail,
            stderr_lines.to_vec(),
        )
    })?;

    let bounded = read_bounded(file, max_bytes, None).map_err(|err| {
        ctx.output_layout_error(
            format!("readable file `{rel_path}`"),
            err.to_string(),
            format!("cannot read pass output `{rel_path}`: {err}"),
            stderr_lines.to_vec(),
        )
    })?;

    if bounded.truncated {
        return Err(PassPackageTransportError {
            stage_index: ctx.stage_index,
            requested_pass: ctx.requested_pass.to_owned(),
            provider: ctx.provider.clone(),
            kind: PassPackageTransportErrorKind::OversizedOutput,
            expected_contract: Some(format!("`{rel_path}` <= {max_bytes} bytes")),
            actual_contract: Some(format!("observed > {max_bytes} bytes")),
            reason: format!("pass output `{rel_path}` exceeded {max_bytes} byte ceiling"),
            refusals: Vec::new(),
            stderr_lines: stderr_lines.to_vec(),
            package_error: None,
            status: exit_status::DATA_ERROR,
        });
    }

    String::from_utf8(bounded.bytes).map_err(|err| PassPackageTransportError {
        stage_index: ctx.stage_index,
        requested_pass: ctx.requested_pass.to_owned(),
        provider: ctx.provider.clone(),
        kind: PassPackageTransportErrorKind::InvalidUtf8,
        expected_contract: Some(format!("valid UTF-8 in `{rel_path}`")),
        actual_contract: Some(format!(
            "invalid UTF-8 at byte offset {}",
            err.utf8_error().valid_up_to()
        )),
        reason: format!(
            "pass output `{rel_path}` is not valid UTF-8 (invalid byte at offset {})",
            err.utf8_error().valid_up_to()
        ),
        refusals: Vec::new(),
        stderr_lines: stderr_lines.to_vec(),
        package_error: None,
        status: exit_status::DATA_ERROR,
    })
}

fn open_regular_nofollow(path: &Path, rel_label: &str) -> Result<fs::File, String> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = options
        .open(path)
        .map_err(|err| format!("open `{rel_label}` without following symlinks: {err}"))?;
    let open_meta = file
        .metadata()
        .map_err(|err| format!("stat open `{rel_label}`: {err}"))?;
    if !open_meta.file_type().is_file() {
        return Err(format!("`{rel_label}` is not a regular file"));
    }
    let link_meta =
        fs::symlink_metadata(path).map_err(|err| format!("lstat `{rel_label}`: {err}"))?;
    if link_meta.file_type().is_symlink() || !link_meta.file_type().is_file() {
        return Err(format!("`{rel_label}` is a symlink or special file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open_meta.dev() != link_meta.dev() || open_meta.ino() != link_meta.ino() {
            return Err(format!("`{rel_label}` changed identity while opening"));
        }
    }
    Ok(file)
}

pub(super) fn is_safe_relative_package_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains(['\\', ':', '\0'])
        && !Path::new(path).is_absolute()
        && path.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && Path::new(part)
                    .components()
                    .all(|component| matches!(component, Component::Normal(_)))
        })
}

fn reject_conflicting_document_paths(paths: &[&str]) -> Result<(), String> {
    let mut dir_prefixes = BTreeSet::new();
    let mut files = BTreeSet::new();
    for &path in paths {
        if !files.insert(path.to_owned()) {
            return Err(format!("duplicate document path `{path}`"));
        }
        record_ancestor_dirs(path, &mut dir_prefixes);
    }
    for file in &files {
        if dir_prefixes.contains(file) {
            return Err(format!(
                "document path `{file}` conflicts with directory prefix"
            ));
        }
    }
    Ok(())
}

fn record_ancestor_dirs(rel_path: &str, dirs: &mut BTreeSet<String>) {
    let mut acc = String::new();
    let parts: Vec<&str> = rel_path.split('/').collect();
    if let Some((_file, parent_parts)) = parts.split_last() {
        for part in parent_parts {
            if !acc.is_empty() {
                acc.push('/');
            }
            acc.push_str(part);
            dirs.insert(acc.clone());
        }
    }
}

#[cfg(test)]
#[path = "pass_package_transport_test.rs"]
mod tests;
