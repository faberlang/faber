//! In-process `faber-emit-c` HIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use serde::Serialize;

use crate::build::{BuildError, build_c_document, build_c_package_dir};
use crate::document::{EmitError, emit_c_document};
use crate::package::emit_c_package_dir;
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_UNAVAILABLE,
    EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `c` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "c"
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match request.verb {
            EmitterVerb::Emit => run_emit(request),
            EmitterVerb::Build => run_build(request),
            EmitterVerb::BuildFiles => Err(refusal_error(
                &Refusal::usage("`c` emitter does not support `build-files`"),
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
        BuildError::ToolchainUnavailable(msg) => refusal_error(
            &Refusal::build("c_compiler_unavailable", "toolchain", msg),
            EXIT_UNAVAILABLE,
        ),
        BuildError::CompileFailed(msg) => refusal_error(
            &Refusal::build("c_compile_failed", "compile", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::LinkFailed(msg) => refusal_error(
            &Refusal::build("c_link_failed", "link", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::Io(msg) => refusal_error(
            &Refusal::build("c_build_io_error", "io", msg),
            EXIT_IO_ERROR,
        ),
    }
}

fn run_emit(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let code = match request.input {
        EmitterInput::Document(doc) => emit_c_document(doc).map(|out| out.code),
        EmitterInput::PackageDir(dir) => emit_c_package_dir(dir).map(|out| out.render_combined()),
    }
    .map_err(|err| emit_error(&err))?;

    let rendered = match request.options.output_format {
        OutputFormat::Json => {
            let payload = JsonEmitOutput { target: "c", code };
            let text = serde_json::to_string_pretty(&payload).map_err(|err| {
                refusal_error(
                    &Refusal::io(format!("failed to serialize output: {err}")),
                    EXIT_IO_ERROR,
                )
            })?;
            format!("{text}\n")
        }
        OutputFormat::Default => code,
        other => {
            return Err(refusal_error(
                &Refusal::usage(format!("unsupported output format `{other:?}` for `c`")),
                EXIT_USAGE,
            ));
        }
    };

    Ok(EmitterPayload::text(rendered))
}

fn run_build(request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    let built = match request.input {
        EmitterInput::Document(doc) => build_c_document(doc),
        EmitterInput::PackageDir(dir) => build_c_package_dir(dir),
    }
    .map_err(|err| build_error(&err))?;

    Ok(EmitterPayload::executable(built.bytes))
}
