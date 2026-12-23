//! In-process `faber-emit-isa` LIR emitter library implementation.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OptMode, OutputFormat,
};
use isa_aarch64::OptLevel;

use crate::build_executable_bytes_for_target;
use crate::document::{DocumentError, TargetArch, compile_for_target};
use crate::protocol::{
    EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `isa` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "isa"
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        let EmitterInput::Document(document) = request.input else {
            let (r, _) = Refusal::usage("`isa` emitter accepts single-document input only");
            return Err(refusal_error(&r, EXIT_USAGE));
        };

        let arch = match request.options.arch.as_deref() {
            Some(triple) => TargetArch::parse(triple).ok_or_else(|| {
                let (r, _) = Refusal::usage(format!(
                    "unsupported `--arch` value `{triple}` (expected `aarch64-apple-darwin` or `x86_64-unknown-linux-gnu`)"
                ));
                refusal_error(&r, EXIT_USAGE)
            })?,
            None => TargetArch::host_default(),
        };
        let opt = match request.options.opt.unwrap_or(OptMode::Basic) {
            OptMode::None => OptLevel::None,
            OptMode::Basic => OptLevel::Basic,
        };

        match request.verb {
            EmitterVerb::Emit => {
                let (_program, compiled) =
                    compile_for_target(document, arch, opt).map_err(|err| doc_error(&err))?;
                match request.options.output_format {
                    OutputFormat::Asm => Ok(EmitterPayload::text(format!("{}\n", compiled.asm))),
                    OutputFormat::Default => Ok(EmitterPayload::bytes(compiled.obj_bytes)),
                    other => {
                        let (r, _) = Refusal::usage(format!(
                            "unsupported output format `{other:?}` for `isa`"
                        ));
                        Err(refusal_error(&r, EXIT_USAGE))
                    }
                }
            }
            EmitterVerb::Build => {
                let exe_bytes =
                    build_executable_bytes_for_target(document, arch, opt).map_err(|msg| {
                        let (r, _) = Refusal::io(msg);
                        refusal_error(&r, EXIT_IO_ERROR)
                    })?;
                Ok(EmitterPayload::executable(exe_bytes))
            }
            EmitterVerb::BuildFiles => {
                let (r, _) = Refusal::usage("`isa` emitter does not support `build-files`");
                Err(refusal_error(&r, EXIT_USAGE))
            }
        }
    }
}

fn refusal_error(refusal: &Refusal, status: u8) -> EmitterError {
    EmitterError::Refusal(EmitterRefusal {
        status,
        kind: refusal.kind.to_owned(),
        category: refusal.category.to_owned(),
        issue: refusal.issue.to_owned(),
        target: refusal.target.to_owned(),
        shape: refusal.shape.clone(),
        message: refusal.message.clone(),
    })
}

fn doc_error(err: &DocumentError) -> EmitterError {
    let status = match err {
        DocumentError::MissingSection(_)
        | DocumentError::Codec(_)
        | DocumentError::Validation(_) => EXIT_DATA_ERROR,
        DocumentError::Capability(_) | DocumentError::Lower { .. } => EXIT_TARGET_REFUSAL,
    };
    let (refusal, _) = Refusal::from_document_error(err);
    refusal_error(&refusal, status)
}
