//! In-process `faber-emit-amd` KIR emitter library implementation.

use faber_emitter_api::{
    AmdOutputMode, EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest,
    EmitterVerb, InProcessEmitter, OutputFormat,
};
use radix_kir::{Program, Target};

use crate::document::{
    DirectProgram, EmitError, decode_kir_document, emit_amd_programs, emit_direct_programs,
    emit_llvm_programs,
};
use crate::protocol::{
    EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `amd` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "amd"
    }

    fn supports_sealed_ir(&self) -> bool {
        true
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
                    "`amd` emitter supports only `emit`, not `{}`",
                    request.verb.as_str()
                )),
                EXIT_USAGE,
            ));
        }

        let mode = request.options.amd_mode.unwrap_or(AmdOutputMode::Llvm);
        let show_kir = request.options.output_format == OutputFormat::Kir;
        let as_json = request.options.output_format == OutputFormat::Json;
        let device_libs = request.options.amd_device_libs.as_deref();

        if mode == AmdOutputMode::Hsaco && show_kir
            || (device_libs.is_some() && mode != AmdOutputMode::Hsaco)
        {
            return Err(refusal_error(
                &Refusal::usage(
                    "`hsaco` requires LLVM output and cannot be combined with `kir`; `amd_device_libs` requires `hsaco`",
                ),
                EXIT_USAGE,
            ));
        }
        if mode == AmdOutputMode::Direct && show_kir {
            return Err(refusal_error(
                &Refusal::usage("`kir` cannot be combined with `direct`"),
                EXIT_USAGE,
            ));
        }

        let owned: Vec<(Program, Target)>;
        let decoded: &[(Program, Target)] = match request.input {
            EmitterInput::Document(document) => {
                owned = decode_kir_document(document)
                    .map_err(|err| emit_error(&EmitError::Document(err)))?;
                &owned
            }
            EmitterInput::SealedIr(ir) => {
                ir.downcast_ref::<Vec<(Program, Target)>>().ok_or_else(|| {
                    refusal_error(
                        &Refusal::usage(
                            "`amd` sealed IR requires `Vec<(radix_kir::Program, radix_kir::Target)>`",
                        ),
                        EXIT_USAGE,
                    )
                })?
            }
            EmitterInput::PackageDir(_) => {
                return Err(refusal_error(
                    &Refusal::usage("`amd` emitter accepts document or sealed KIR input only"),
                    EXIT_USAGE,
                ));
            }
        };

        if mode == AmdOutputMode::Hsaco && as_json {
            let programs = emit_amd_programs(decoded).map_err(|err| emit_error(&err))?;
            let mut compiled = Vec::with_capacity(programs.len());
            for program in programs {
                let arch = program
                    .target_id
                    .strip_prefix("amdgcn-")
                    .unwrap_or("gfx942");
                let bytes =
                    crate::amd::compile_amdgpu_to_code_object(&program.llvm_ir, arch, device_libs)
                        .map_err(|err| {
                            refusal_error(
                                &Refusal::new(
                                    "target_refusal",
                                    "toolchain",
                                    "amd_toolchain_error",
                                    "hsaco",
                                    err,
                                ),
                                EXIT_TARGET_REFUSAL,
                            )
                        })?;
                compiled.push(DirectProgram {
                    name: program.name,
                    target_id: program.target_id,
                    hsaco: bytes,
                    dispatch: program.dispatch,
                });
            }
            let bytes = serde_json::to_vec_pretty(&compiled).map_err(|err| {
                refusal_error(
                    &Refusal::io(format!("failed to serialize output: {err}")),
                    EXIT_IO_ERROR,
                )
            })?;
            return Ok(EmitterPayload::bytes(bytes));
        }

        let bytes = match mode {
            AmdOutputMode::Direct => {
                let mut programs = emit_direct_programs(decoded).map_err(|err| emit_error(&err))?;
                if as_json {
                    serde_json::to_vec_pretty(&programs).map_err(|err| {
                        refusal_error(
                            &Refusal::io(format!("failed to serialize output: {err}")),
                            EXIT_IO_ERROR,
                        )
                    })?
                } else if programs.len() == 1 {
                    programs.remove(0).hsaco
                } else {
                    return Err(refusal_error(
                        &Refusal::io(
                            "direct output requires exactly one program; use JSON output for multiple programs",
                        ),
                        EXIT_IO_ERROR,
                    ));
                }
            }
            AmdOutputMode::Llvm if as_json => {
                let programs = emit_amd_programs(decoded).map_err(|err| emit_error(&err))?;
                serde_json::to_vec_pretty(&programs).map_err(|err| {
                    refusal_error(
                        &Refusal::io(format!("failed to serialize output: {err}")),
                        EXIT_IO_ERROR,
                    )
                })?
            }
            AmdOutputMode::Llvm => emit_llvm_programs(decoded, show_kir)
                .map_err(|err| emit_error(&err))?
                .into_bytes(),
            AmdOutputMode::Hsaco => {
                let llvm = emit_llvm_programs(decoded, false).map_err(|err| emit_error(&err))?;
                crate::amd::compile_amdgpu_to_code_object(&llvm, "gfx942", device_libs).map_err(
                    |err| {
                        refusal_error(
                            &Refusal::new(
                                "target_refusal",
                                "toolchain",
                                "amd_toolchain_error",
                                "hsaco",
                                err,
                            ),
                            EXIT_TARGET_REFUSAL,
                        )
                    },
                )?
            }
        };

        Ok(EmitterPayload::bytes(bytes))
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
