//! In-process `faber-emit-python` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};

use crate::document::decode_hir_document;
use crate::package::{build_package_files, emit_package_single_stream, emit_single_unit};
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
    let EmitterInput::PackageDir(dir) = request.input else {
        return Err(refusal_error(&Refusal::usage(
            "`build-files` requires a package transport directory",
        )));
    };
    let bundle = build_package_files(dir).map_err(|r| refusal_error(&r))?;
    let mut serialized = serde_json::to_string(&bundle).map_err(|err| {
        refusal_error(&Refusal::io(format!(
            "failed to serialize package bundle: {err}"
        )))
    })?;
    serialized.push('\n');
    Ok(EmitterPayload::text(serialized))
}
