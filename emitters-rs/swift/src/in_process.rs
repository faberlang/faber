//! In-process `faber-emit-swift` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use radix_hir_fhir::HirArtifact;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedUnit, reconstruct};
use serde::Serialize;

use crate::build::{
    BuildError, BuildKind, build_swift_document, build_swift_loaded_unit, build_swift_package_dir,
    build_swift_package_units,
};
use crate::document::{EmitError, emit_swift_document_with_options};
use crate::loaded_adapter::{EmitOptions, emit_loaded_unit};
use crate::package::{emit_swift_package_dir_with_options, emit_swift_package_units_with_options};
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_UNAVAILABLE,
    EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `swift` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "swift"
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match request.verb {
            EmitterVerb::Emit => run_emit(request),
            EmitterVerb::Build => run_build(request),
            EmitterVerb::BuildFiles => Err(refusal_error(
                &Refusal::usage("`swift` emitter does not support `build-files`"),
                EXIT_USAGE,
            )),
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
            &Refusal::build("swift_runtime_not_found", "runtime", msg),
            EXIT_UNAVAILABLE,
        ),
        BuildError::ToolchainUnavailable(msg) => refusal_error(
            &Refusal::build("swift_toolchain_unavailable", "toolchain", msg),
            EXIT_UNAVAILABLE,
        ),
        BuildError::CompileFailed(msg) => refusal_error(
            &Refusal::build("swift_compile_failed", "compile", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::Io(msg) => refusal_error(
            &Refusal::build("swift_build_io_error", "io", msg),
            EXIT_IO_ERROR,
        ),
    }
}

fn run_emit(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let options = EmitOptions {
        library: request.options.library,
    };
    let emitted = match request.input {
        EmitterInput::Document(doc) => emit_swift_document_with_options(doc, &options),
        EmitterInput::PackageDir(dir) => emit_swift_package_dir_with_options(dir, &options),
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                emit_loaded_unit(unit, &options).map_err(EmitError::from)
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                reconstruct(artifact.clone())
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|unit| emit_loaded_unit(&unit, &options).map_err(EmitError::from))
            } else if let Some((package, units)) =
                ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>()
            {
                emit_swift_package_units_with_options(package, units, &options)
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|units| {
                        emit_swift_package_units_with_options(package, &units, &options)
                    })
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`swift` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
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
                target: "swift",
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
                &Refusal::usage(format!("unsupported output format `{other:?}` for `swift`")),
                EXIT_USAGE,
            ));
        }
    };

    Ok(EmitterPayload::text(rendered))
}

fn run_build(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let built = match request.input {
        EmitterInput::Document(doc) => build_swift_document(doc),
        EmitterInput::PackageDir(dir) => build_swift_package_dir(dir),
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                build_swift_loaded_unit(unit)
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                reconstruct(artifact.clone())
                    .map_err(|err| {
                        BuildError::Emit(EmitError::Document(crate::document::DocumentError::from(
                            err,
                        )))
                    })
                    .and_then(|unit| build_swift_loaded_unit(&unit))
            } else if let Some((package, units)) =
                ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>()
            {
                build_swift_package_units(package, units)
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
                    .and_then(|units| build_swift_package_units(package, &units))
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`swift` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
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
