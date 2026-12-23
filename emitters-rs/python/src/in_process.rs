//! In-process `faber-emit-python` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use radix_hir_fhir::HirArtifact;
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedUnit, reconstruct};

use crate::document::decode_hir_document;
use crate::package::{
    build_package_files, build_package_files_units, emit_package_single_stream,
    emit_package_single_stream_units, emit_single_unit,
};
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal,
    capabilities_json,
};

/// In-process emitter library handle for the `python` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "python"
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
            EmitterVerb::BuildFiles => run_build_files(request),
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
    let status = refusal_code(refusal);
    if refusal.file.is_some() {
        return EmitterError::RawRefusalJson {
            status,
            json_line: refusal.to_json_line(),
        };
    }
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

fn emit_single_or_package(input: EmitterInput<'_>) -> Result<String, EmitterError> {
    match input {
        EmitterInput::PackageDir(dir) => {
            emit_package_single_stream(dir).map_err(|r| refusal_error(&r))
        }
        EmitterInput::Document(doc) => {
            let unit = decode_hir_document(doc)
                .map_err(|err| refusal_error(&Refusal::from_document_error(&err)))?;
            emit_single_unit(&unit).map_err(|r| refusal_error(&r))
        }
        EmitterInput::SealedIr(ir) => {
            if let Some(unit) = ir.downcast_ref::<LoadedUnit>() {
                emit_single_unit(unit).map_err(|r| refusal_error(&r))
            } else if let Some(artifact) = ir.downcast_ref::<HirArtifact>() {
                let unit = reconstruct(artifact.clone()).map_err(|err| {
                    refusal_error(&Refusal::from_document_error(
                        &crate::document::DocumentError::from(err),
                    ))
                })?;
                emit_single_unit(&unit).map_err(|r| refusal_error(&r))
            } else if let Some((package, units)) =
                ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>()
            {
                emit_package_single_stream_units(package, units).map_err(|r| refusal_error(&r))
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
                emit_package_single_stream_units(package, &units).map_err(|r| refusal_error(&r))
            } else {
                Err(refusal_error(&Refusal::usage(
                    "`python` sealed IR requires `LoadedUnit`, `HirArtifact`, or `(EmitterPackage, Vec<HirArtifact>)`",
                )))
            }
        }
    }
}

fn run_emit(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let source = emit_single_or_package(request.input)?;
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
                "unsupported output format `{other:?}` for `python`"
            ))));
        }
    };
    Ok(EmitterPayload::text(rendered))
}

fn run_build(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let source = emit_single_or_package(request.input)?;
    let artifact = if source.starts_with("#!") {
        source
    } else {
        format!("#!/usr/bin/env python3\n{source}")
    };
    Ok(EmitterPayload::executable(artifact.into_bytes()))
}

fn run_build_files(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let bundle = match request.input {
        EmitterInput::PackageDir(dir) => build_package_files(dir).map_err(|r| refusal_error(&r))?,
        EmitterInput::SealedIr(ir) => {
            if let Some((package, units)) = ir.downcast_ref::<(EmitterPackage, Vec<LoadedUnit>)>() {
                build_package_files_units(package, units).map_err(|r| refusal_error(&r))?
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
                build_package_files_units(package, &units).map_err(|r| refusal_error(&r))?
            } else {
                return Err(refusal_error(&Refusal::usage(
                    "`python build-files` sealed IR requires `(EmitterPackage, Vec<HirArtifact>)`",
                )));
            }
        }
        EmitterInput::Document(_) => {
            return Err(refusal_error(&Refusal::usage(
                "`build-files` requires a package input",
            )));
        }
    };
    let mut serialized = serde_json::to_string(&bundle).map_err(|err| {
        refusal_error(&Refusal::io(format!(
            "failed to serialize package bundle: {err}"
        )))
    })?;
    serialized.push('\n');
    Ok(EmitterPayload::text(serialized))
}
