//! In-process wrapper for the Stage-1-generated pure-Faber ISA emitter.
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

#[cfg(faber_generated_isa)]
mod bridge;
mod constant;
#[cfg(faber_generated_isa)]
include!(concat!(env!("OUT_DIR"), "/generated.rs"));

/// Generated ISA provider.
pub struct Emitter;
/// Provider registered by the bundle.
pub static PLUGIN: Emitter = Emitter;

/// Whether Stage-1 generated ISA source was compiled into this provider.
pub const fn is_available() -> bool {
    cfg!(faber_generated_isa)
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
        target: "isa".into(),
        shape: shape.into(),
        message,
    })
}
fn usage(message: String) -> EmitterError {
    refusal(64, "usage", "usage", "isa_usage_error", "cli", message)
}
#[cfg(faber_generated_isa)]
fn unsupported(message: String) -> EmitterError {
    refusal(
        2,
        "refusal",
        "not_yet",
        "isa_unsupported_lir",
        "lir",
        message,
    )
}

#[cfg(faber_generated_isa)]
impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "isa"
    }
    fn supports_sealed_ir(&self) -> bool {
        true
    }
    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(protocol::capabilities_json())
    }
    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        if request.verb != EmitterVerb::Emit {
            return Err(usage(
                "`isa` supports emit only; the host links object files".into(),
            ));
        }
        let arch = request.options.arch.unwrap_or_else(|| {
            if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
                "x86_64-unknown-linux-gnu".into()
            } else {
                "aarch64-apple-darwin".into()
            }
        });
        if !object::supports_arch(arch.clone()) {
            return Err(usage(format!("unsupported `--arch` value: {arch}")));
        }
        let basic = request.options.opt.unwrap_or(OptMode::Basic) == OptMode::Basic;
        let tokens = isa_lir::default_display_tokens();
        let asm = match request.options.output_format {
            OutputFormat::Asm => true,
            OutputFormat::Default => false,
            other => {
                return Err(usage(format!(
                    "unsupported output format `{other:?}` for `isa`"
                )));
            }
        };
        match request.input {
            EmitterInput::Document(document) => {
                let payload =
                    protocol::extract_lir_section(document.to_owned()).map_err(|message| {
                        refusal(
                            65,
                            "refusal",
                            "section",
                            "isa_missing_lir_section",
                            "section",
                            message,
                        )
                    })?;
                if asm {
                    object::emit_assembly_payload(payload, arch, basic, &tokens)
                        .map(EmitterPayload::text)
                        .map_err(unsupported)
                } else {
                    object::emit_payload(payload, arch, basic, &tokens)
                        .map(|bytes| EmitterPayload::bytes(macho::to_b8_list(&bytes)))
                        .map_err(unsupported)
                }
            }
            EmitterInput::SealedIr(ir) => {
                let program = ir
                    .downcast_ref::<radix_lir::Program>()
                    .ok_or_else(|| usage("`isa` sealed IR requires `radix_lir::Program`".into()))?;
                let decoded = bridge::convert(program).map_err(unsupported)?;
                if asm {
                    object::emit_assembly_program(&decoded, arch, basic, &tokens)
                        .map(EmitterPayload::text)
                        .map_err(unsupported)
                } else {
                    object::emit_program(&decoded, arch, basic, &tokens)
                        .map(|bytes| EmitterPayload::bytes(macho::to_b8_list(&bytes)))
                        .map_err(unsupported)
                }
            }
            EmitterInput::PackageDir(_) => Err(usage(
                "`isa` accepts document or sealed LIR input only".into(),
            )),
        }
    }
}

#[cfg(not(faber_generated_isa))]
impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "isa"
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Err(missing_generated_source())
    }

    fn execute(&self, _request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        Err(missing_generated_source())
    }
}

#[cfg(not(faber_generated_isa))]
fn missing_generated_source() -> EmitterError {
    refusal(
        69,
        "refusal",
        "unavailable",
        "missing_stage1_emitter",
        "build",
        "ISA emitter was built without generated sources; see emitters-gen/isa/README.md".into(),
    )
}
