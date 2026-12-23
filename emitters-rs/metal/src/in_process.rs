//! In-process `faber-emit-metal` KIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};

use crate::document::{
    EmitError, emit_metal_document_with_taken, emit_metal_module_with_taken, emit_msl_module,
};
use crate::protocol::{
    EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `metal` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "metal"
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        capabilities_json().map_err(|err| {
            refusal_error(
                &Refusal::io(format!("failed to serialize capabilities: {err}")),
                EXIT_IO_ERROR,
            )
        })
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        if request.verb != EmitterVerb::Emit {
            return Err(refusal_error(
                &Refusal::usage(format!(
                    "`metal` emitter supports only `emit`, not `{}`",
                    request.verb.as_str()
                )),
                EXIT_USAGE,
            ));
        }
        let EmitterInput::Document(document) = request.input else {
            return Err(refusal_error(
                &Refusal::usage("`metal` emitter accepts single-document input only"),
                EXIT_USAGE,
            ));
        };

        let text = match request.options.output_format {
            OutputFormat::ModuleJson => {
                let module = emit_metal_module_with_taken(document, &request.options.taken)
                    .map_err(|err| emit_error(&err))?;
                let json = serde_json::to_string_pretty(&module).map_err(|err| {
                    refusal_error(
                        &Refusal::io(format!("failed to serialize output: {err}")),
                        EXIT_IO_ERROR,
                    )
                })?;
                format!("{json}\n")
            }
            OutputFormat::Json => {
                let programs = emit_metal_document_with_taken(document, &request.options.taken)
                    .map_err(|err| emit_error(&err))?;
                let json = serde_json::to_string_pretty(&programs).map_err(|err| {
                    refusal_error(
                        &Refusal::io(format!("failed to serialize output: {err}")),
                        EXIT_IO_ERROR,
                    )
                })?;
                format!("{json}\n")
            }
            OutputFormat::Kir => emit_msl_module(document, true).map_err(|err| emit_error(&err))?,
            OutputFormat::Default => {
                emit_msl_module(document, false).map_err(|err| emit_error(&err))?
            }
            other => {
                return Err(refusal_error(
                    &Refusal::usage(format!("unsupported output format `{other:?}` for `metal`")),
                    EXIT_USAGE,
                ));
            }
        };

        Ok(EmitterPayload::text(text))
    }
}

fn refusal_error(refusal: &Refusal, status: u8) -> EmitterError {
    EmitterError::Refusal(EmitterRefusal {
        status,
        kind: refusal.kind.clone(),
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
        EmitError::Print { .. } => EXIT_TARGET_REFUSAL,
    };
    let (refusal, _) = Refusal::from_emit_error(error);
    refusal_error(&refusal, status)
}
