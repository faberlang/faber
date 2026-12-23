//! In-process `faber-emit-ts` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use radix_hir_fhir::HirArtifact;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedUnit, reconstruct};

use crate::document::decode_hir_document;
use crate::node_artifact;
use crate::package::{
    emit_package_source, emit_package_source_units, emit_single_unit, plan_package_modules,
    plan_package_modules_units, plan_single_unit,
};
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal,
    capabilities_json,
};

/// In-process emitter library handle for the `ts` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "ts"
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
            EmitterVerb::BuildFiles => Err(refusal_error(&Refusal::usage(
                "`ts` emitter does not support `build-files`",
            ))),
        }
    }
}

fn refusal_code(refusal: &Refusal) -> u8 {
    match refusal.category.as_str() {
        "usage" => EXIT_USAGE,
        "io" => EXIT_IO_ERROR,
        "target_refusal" | "not_yet" => EXIT_TARGET_REFUSAL,
        "build" => EXIT_BUILD_ERROR,
        _ => EXIT_DATA_ERROR,
    }
}

fn refusal_error(refusal: &Refusal) -> EmitterError {
    EmitterError::Refusal(EmitterRefusal {
        status: refusal_code(refusal),
        kind: refusal.kind.to_owned(),
        category: refusal.category.clone(),
        issue: refusal.issue.clone(),
        target: refusal.target.to_owned(),
        shape: refusal.shape.clone(),
        message: refusal.message.clone(),
    })
}

fn run_emit(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let source = match request.input {
        EmitterInput::PackageDir(dir) => emit_package_source(dir).map_err(|r| refusal_error(&r))?,
        EmitterInput::Document(doc) => {
            let unit = decode_hir_document(doc)
                .map_err(|err| refusal_error(&Refusal::from_document_error(&err)))?;
            emit_single_unit(&unit).map_err(|r| refusal_error(&r))?
        }
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                emit_single_unit(unit).map_err(|r| refusal_error(&r))?
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                let unit = reconstruct(artifact.clone()).map_err(|err| {
                    refusal_error(&Refusal::from_document_error(
                        &crate::document::DocumentError::from(err),
                    ))
                })?;
                emit_single_unit(&unit).map_err(|r| refusal_error(&r))?
            } else if let Some((package, units)) =
                ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>()
            {
                emit_package_source_units(package, units).map_err(|r| refusal_error(&r))?
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                let units = artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| {
                        refusal_error(&Refusal::from_document_error(
                            &crate::document::DocumentError::from(err),
                        ))
                    })?;
                emit_package_source_units(package, &units).map_err(|r| refusal_error(&r))?
            } else {
                return Err(refusal_error(&Refusal::usage(
                    "`ts` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                )));
            }
        }
    };

    let rendered = match request.options.output_format {
        OutputFormat::Json => {
            let mut serialized = serde_json::to_string(&serde_json::json!({ "code": source }))
                .map_err(|err| {
                    refusal_error(&Refusal::io(format!("failed to serialize json: {err}")))
                })?;
            serialized.push('\n');
            serialized
        }
        OutputFormat::Default => source,
        other => {
            return Err(refusal_error(&Refusal::usage(format!(
                "unsupported output format `{other:?}` for `ts`"
            ))));
        }
    };

    Ok(EmitterPayload::text(rendered))
}

fn run_build(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let plan = match request.input {
        EmitterInput::PackageDir(dir) => {
            plan_package_modules(dir).map_err(|r| refusal_error(&r))?
        }
        EmitterInput::Document(doc) => {
            let unit = decode_hir_document(doc)
                .map_err(|err| refusal_error(&Refusal::from_document_error(&err)))?;
            plan_single_unit(&unit).map_err(|r| refusal_error(&r))?
        }
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                plan_single_unit(unit).map_err(|r| refusal_error(&r))?
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                let unit = reconstruct(artifact.clone()).map_err(|err| {
                    refusal_error(&Refusal::from_document_error(
                        &crate::document::DocumentError::from(err),
                    ))
                })?;
                plan_single_unit(&unit).map_err(|r| refusal_error(&r))?
            } else if let Some((package, units)) =
                ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>()
            {
                plan_package_modules_units(package, units).map_err(|r| refusal_error(&r))?
            } else if let Some((package, artifacts)) =
                ir.downcast_ref::<(EmitterPackage, Vec<HirArtifact>)>()
            {
                let units = artifacts
                    .iter()
                    .cloned()
                    .map(reconstruct)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| {
                        refusal_error(&Refusal::from_document_error(
                            &crate::document::DocumentError::from(err),
                        ))
                    })?;
                plan_package_modules_units(package, &units).map_err(|r| refusal_error(&r))?
            } else {
                return Err(refusal_error(&Refusal::usage(
                    "`ts` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                )));
            }
        }
    };

    let artifact = node_artifact::build_modules(&plan.entry_url, &plan.modules)
        .map_err(|msg| refusal_error(&Refusal::build("ts_build_failed", "build", msg)))?;

    Ok(EmitterPayload::executable(artifact.into_bytes()))
}
