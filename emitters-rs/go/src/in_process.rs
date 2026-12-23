//! In-process `faber-emit-go` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use radix_hir_fhir::HirArtifact;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedUnit, reconstruct};
use serde::Serialize;

use crate::document::{EmitError, emit_go_document};
use crate::loaded_adapter::{EmitOptions, emit_loaded_unit};
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal,
    capabilities_json,
};

/// In-process emitter library handle for the `go` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "go"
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
                &Refusal::usage("`go` emitter does not support `build-files`"),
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

fn run_emit(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let emitted = match request.input {
        EmitterInput::Document(doc) => emit_go_document(doc),
        EmitterInput::PackageDir(dir) => crate::package::emit_package(dir),
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                emit_loaded_unit(unit, &EmitOptions::default()).map_err(EmitError::from)
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                reconstruct(artifact.clone())
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|unit| emit_loaded_unit(&unit, &EmitOptions::default()).map_err(EmitError::from))
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| EmitError::Document(crate::document::DocumentError::from(err)))
                    .and_then(|units| crate::package::emit_package_units(package, units))
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`go` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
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
                target: "go",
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
                &Refusal::usage(format!("unsupported output format `{other:?}` for `go`")),
                EXIT_USAGE,
            ));
        }
    };

    Ok(EmitterPayload::text(rendered))
}

fn run_build(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let bytes = match request.input {
        EmitterInput::PackageDir(dir) => {
            let plan = crate::package::emit_package_plan(dir).map_err(|err| emit_error(&err))?;
            crate::build::build_modules(&plan.entry_code, &plan.modules).map_err(|e| {
                refusal_error(
                    &Refusal::build("go_build_failed", "build", e),
                    EXIT_BUILD_ERROR,
                )
            })?
        }
        EmitterInput::Document(doc) => {
            let emitted = emit_go_document(doc).map_err(|err| emit_error(&err))?;
            crate::build::build(&emitted.code).map_err(|e| {
                refusal_error(
                    &Refusal::build("go_build_failed", "build", e),
                    EXIT_BUILD_ERROR,
                )
            })?
        }
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                let emitted = emit_loaded_unit(unit, &EmitOptions::default())
                    .map_err(|err| emit_error(&EmitError::from(err)))?;
                crate::build::build(&emitted.code).map_err(|e| {
                    refusal_error(
                        &Refusal::build("go_build_failed", "build", e),
                        EXIT_BUILD_ERROR,
                    )
                })?
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                let unit = reconstruct(artifact.clone()).map_err(|err| {
                    emit_error(&EmitError::Document(crate::document::DocumentError::from(
                        err,
                    )))
                })?;
                let emitted = emit_loaded_unit(&unit, &EmitOptions::default())
                    .map_err(|err| emit_error(&EmitError::from(err)))?;
                crate::build::build(&emitted.code).map_err(|e| {
                    refusal_error(
                        &Refusal::build("go_build_failed", "build", e),
                        EXIT_BUILD_ERROR,
                    )
                })?
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                let units = artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| {
                        emit_error(&EmitError::Document(crate::document::DocumentError::from(
                            err,
                        )))
                    })?;
                let plan = crate::package::emit_package_plan_units(package, units)
                    .map_err(|err| emit_error(&err))?;
                crate::build::build_modules(&plan.entry_code, &plan.modules).map_err(|e| {
                    refusal_error(
                        &Refusal::build("go_build_failed", "build", e),
                        EXIT_BUILD_ERROR,
                    )
                })?
            } else {
                return Err(refusal_error(
                    &Refusal::usage(
                        "`go` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                    ),
                    EXIT_USAGE,
                ));
            }
        }
    };

    Ok(EmitterPayload::executable(bytes))
}
