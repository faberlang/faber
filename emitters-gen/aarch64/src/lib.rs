//! In-process wrapper for the Stage-1-generated pure-Faber AArch64 direct-ISA emitter.
#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    unused_variables,
    unused_mut,
    unused_imports,
    unused_assignments,
    unused_parens,
    unused_braces,
    unused_must_use,
    unreachable_code,
    unreachable_patterns,
    path_statements,
    dropping_copy_types,
    clippy::all,
    clippy::pedantic
)]

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter, OptMode, OutputFormat,
};

#[cfg(faber_generated_aarch64)]
include!(concat!(env!("OUT_DIR"), "/generated.rs"));

/// Generated AArch64 provider.
pub struct Emitter;
/// Provider registered by the bundle.
pub static PLUGIN: Emitter = Emitter;

/// Whether Stage-1 generated AArch64 source was compiled into this provider.
pub const fn is_available() -> bool {
    cfg!(faber_generated_aarch64)
}

fn refusal(
    status: u8,
    kind: &str,
    category: &str,
    issue: &str,
    shape: &str,
    message: String,
) -> EmitterError {
    EmitterError::Refusal(EmitterRefusal {
        status,
        kind: kind.into(),
        category: category.into(),
        issue: issue.into(),
        target: "aarch64".into(),
        shape: shape.into(),
        message,
    })
}

fn usage(message: String) -> EmitterError {
    refusal(64, "usage", "usage", "aarch64_usage_error", "cli", message)
}

#[cfg(faber_generated_aarch64)]
fn map_pipeline_error(err: pipeline::PipelineError) -> EmitterError {
    let mapped = pipeline_refusal(err.stage, err.message);
    EmitterError::Refusal(EmitterRefusal {
        status: 65,
        kind: mapped.kind,
        category: mapped.category,
        issue: mapped.code,
        target: mapped.target,
        shape: mapped.item,
        message: mapped.message,
    })
}

#[cfg(faber_generated_aarch64)]
impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "aarch64"
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(capabilities_json())
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        if request.verb != EmitterVerb::Emit {
            return Err(usage(
                "`aarch64` supports emit only; the host links object files".into(),
            ));
        }
        let arch = request.options.arch.unwrap_or_else(detect_default_arch);
        if !pipeline::supports_arch(arch.clone()) {
            return Err(usage(format!("unsupported `--arch` value: {arch}")));
        }
        let opt_code = match request.options.opt.unwrap_or(OptMode::Basic) {
            OptMode::None => 0,
            OptMode::Basic => 2,
        };
        let asm = match request.options.output_format {
            OutputFormat::Asm => true,
            OutputFormat::Default => false,
            other => {
                return Err(usage(format!(
                    "unsupported output format `{other:?}` for `aarch64`"
                )));
            }
        };
        match request.input {
            EmitterInput::Document(document) => {
                if asm {
                    pipeline::emit_assembly_document(document.to_owned(), arch, opt_code)
                        .map(EmitterPayload::text)
                        .map_err(map_pipeline_error)
                } else {
                    pipeline::emit_document(document.to_owned(), arch, opt_code)
                        .map(EmitterPayload::bytes)
                        .map_err(map_pipeline_error)
                }
            }
            EmitterInput::SealedIr(ir) => {
                let program = ir.downcast_ref::<radix_lir::Program>().ok_or_else(|| {
                    usage("`aarch64` sealed IR requires `radix_lir::Program`".into())
                })?;
                let decoded = faber_lir_bridge::convert(program).map_err(|message| {
                    map_pipeline_error(pipeline::PipelineError {
                        stage: "validate".into(),
                        message,
                    })
                })?;
                if asm {
                    pipeline::emit_assembly_program(&decoded.prog, arch, opt_code)
                        .map(EmitterPayload::text)
                        .map_err(map_pipeline_error)
                } else {
                    pipeline::emit_program(&decoded.prog, arch, opt_code)
                        .map(EmitterPayload::bytes)
                        .map_err(map_pipeline_error)
                }
            }
            EmitterInput::PackageDir(_) => Err(usage(
                "`aarch64` accepts document or sealed LIR input only".into(),
            )),
        }
    }
}

#[cfg(not(faber_generated_aarch64))]
impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "aarch64"
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Err(missing_generated_source())
    }

    fn execute(&self, _request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        Err(missing_generated_source())
    }
}

#[cfg(not(faber_generated_aarch64))]
fn missing_generated_source() -> EmitterError {
    refusal(
        69,
        "refusal",
        "unavailable",
        "missing_stage1_emitter",
        "build",
        "AArch64 emitter was built without generated sources; see emitters-gen/aarch64/README.md"
            .into(),
    )
}

#[cfg(test)]
#[path = "provider_test.rs"]
mod tests;
