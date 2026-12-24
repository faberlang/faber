//! In-process `faber-emit-rust` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use radix_hir_fhir::HirArtifact;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedUnit, reconstruct};
use serde::Serialize;

use crate::build::{
    BuildError, BuildKind, BuildOptions, build_rust_document_with_options,
    build_rust_emitter_package_with_options, build_rust_loaded_unit_with_options,
    build_rust_package_dir_with_options,
};
use crate::document::{EmitError, emit_rust_document_with_options};
use crate::loaded_adapter::{EmitOptions, emit_loaded_unit};
use crate::package::{
    emit_emitter_package, emit_emitter_package_external_norma,
    emit_rust_package_dir_external_norma, emit_rust_package_dir_with_options,
};
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_UNAVAILABLE,
    EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `rust` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "rust"
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match request.verb {
            EmitterVerb::Emit => run_emit(request, false),
            EmitterVerb::Build => run_build(request),
            EmitterVerb::BuildFiles => Err(refusal_error(
                &Refusal::usage("`rust` emitter does not support `build-files`"),
                EXIT_USAGE,
            )),
        }
    }
}

/// Explicit Stage-1-only configuration. Normal emitter entrypoints never read
/// process environment or substitute provider modules.
#[doc(hidden)]
pub struct Stage1ExternalNormaEmitter;

impl InProcessEmitter for Stage1ExternalNormaEmitter {
    fn target(&self) -> &'static str {
        "rust"
    }
    fn supports_sealed_ir(&self) -> bool {
        true
    }
    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }
    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match request.verb {
            EmitterVerb::Emit => run_emit(request, true),
            _ => Emitter.execute(request),
        }
    }
}

#[derive(Serialize)]
struct JsonEmitOutput {
    target: &'static str,
    code: String,
}

fn refusal_error(refusal: &Refusal, status: u8) -> EmitterError {
    EmitterError::Refusal(EmitterRefusal {
        status,
        kind: refusal.kind.to_owned(),
        category: refusal.category.clone(),
        issue: refusal.issue.clone(),
        target: refusal.target.to_owned(),
        shape: refusal.shape.clone(),
        message: refusal.message.clone(),
    })
}

fn emit_error(error: &EmitError) -> EmitterError {
    let status = match error {
        EmitError::Document(_) => EXIT_DATA_ERROR,
        EmitError::Codegen(_) => EXIT_TARGET_REFUSAL,
    };
    let (refusal, _) = Refusal::from_emit_error(error);
    refusal_error(&refusal, status)
}

fn build_error(err: &BuildError) -> EmitterError {
    match err {
        BuildError::Emit(emit_err) => emit_error(emit_err),
        BuildError::RuntimeNotFound(msg) => refusal_error(
            &Refusal::build("rust_runtime_not_found", "runtime", msg),
            EXIT_UNAVAILABLE,
        ),
        BuildError::ToolchainUnavailable(msg) => refusal_error(
            &Refusal::build("rust_toolchain_unavailable", "toolchain", msg),
            EXIT_UNAVAILABLE,
        ),
        BuildError::CompileFailed(msg) => refusal_error(
            &Refusal::build("rust_compile_failed", "compile", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::Io(msg) => refusal_error(
            &Refusal::build("rust_build_io_error", "io", msg),
            EXIT_IO_ERROR,
        ),
    }
}

fn run_emit(
    request: EmitterRequest<'_>,
    external_norma: bool,
) -> Result<EmitterPayload, EmitterError> {
    let options = EmitOptions {
        omit_entry: request.options.library,
        ..EmitOptions::default()
    };
    let emitted = match request.input {
        EmitterInput::Document(doc) => emit_rust_document_with_options(doc, &options),
        EmitterInput::PackageDir(dir) if external_norma => emit_rust_package_dir_external_norma(dir, &options),
        EmitterInput::PackageDir(dir) => emit_rust_package_dir_with_options(dir, &options),
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                emit_loaded_unit(unit, &options).map_err(EmitError::from)
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                reconstruct(artifact.clone())
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|unit| emit_loaded_unit(&unit, &options).map_err(EmitError::from))
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|units| if external_norma {
                        emit_emitter_package_external_norma(package, units, &options)
                    } else {
                        emit_emitter_package(package, units, &options)
                    })
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`rust` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                    ),
                    EXIT_USAGE,
                ));
            }
        }
    }
    .map_err(|err| emit_error(&err))?;

    let rendered = match request.options.output_format {
        OutputFormat::Json => {
            let payload = JsonEmitOutput {
                target: "rust",
                code: emitted.code,
            };
            let text = serde_json::to_string_pretty(&payload).map_err(|err| {
                refusal_error(
                    &Refusal::io(format!("failed to serialize output: {err}")),
                    EXIT_IO_ERROR,
                )
            })?;
            format!("{text}\n")
        }
        OutputFormat::Default => emitted.code,
        other => {
            return Err(refusal_error(
                &Refusal::usage(format!("unsupported output format `{other:?}` for `rust`")),
                EXIT_USAGE,
            ));
        }
    };

    Ok(EmitterPayload::text(rendered))
}

fn run_build(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let options = BuildOptions {
        builtin_norma: request.options.builtin_norma,
        ..BuildOptions::default()
    };
    let built = match request.input {
        EmitterInput::Document(doc) => build_rust_document_with_options(doc, &options),
        EmitterInput::PackageDir(dir) => build_rust_package_dir_with_options(dir, &options),
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                build_rust_loaded_unit_with_options(unit, &options)
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                reconstruct(artifact.clone())
                    .map_err(|err| {
                        BuildError::Emit(EmitError::Document(crate::document::DocumentError::from(
                            err,
                        )))
                    })
                    .and_then(|unit| {
                        build_rust_loaded_unit_with_options(&unit, &options)
                    })
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| {
                        BuildError::Emit(EmitError::Document(crate::document::DocumentError::from(
                            err,
                        )))
                    })
                    .and_then(|units| {
                        build_rust_emitter_package_with_options(
                            package,
                            units,
                            &options,
                        )
                    })
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`rust` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                    ),
                    EXIT_USAGE,
                ));
            }
        }
    }
    .map_err(|err| build_error(&err))?;

    Ok(EmitterPayload {
        bytes: built.bytes,
        executable: built.kind == BuildKind::Binary,
    })
}
