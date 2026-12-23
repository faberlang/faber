//! In-process `faber-emit-rust` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use serde::Serialize;

use crate::build::{BuildError, BuildKind, build_rust_document, build_rust_package_dir};
use crate::document::{EmitError, emit_rust_document_with_options};
use crate::loaded_adapter::EmitOptions;
use crate::package::emit_rust_package_dir_with_options;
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

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match request.verb {
            EmitterVerb::Emit => run_emit(request),
            EmitterVerb::Build => run_build(request),
            EmitterVerb::BuildFiles => Err(refusal_error(
                &Refusal::usage("`rust` emitter does not support `build-files`"),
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

fn run_emit(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let options = EmitOptions {
        omit_entry: request.options.library,
        ..EmitOptions::default()
    };
    let emitted = match request.input {
        EmitterInput::Document(doc) => emit_rust_document_with_options(doc, &options),
        EmitterInput::PackageDir(dir) => emit_rust_package_dir_with_options(dir, &options),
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
    let built = match request.input {
        EmitterInput::Document(doc) => build_rust_document(doc),
        EmitterInput::PackageDir(dir) => build_rust_package_dir(dir),
    }
    .map_err(|err| build_error(&err))?;

    Ok(EmitterPayload {
        bytes: built.bytes,
        executable: built.kind == BuildKind::Binary,
    })
}
