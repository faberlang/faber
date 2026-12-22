//! In-process `faber-emit-amd` KIR emitter plugin implementation.

use std::fs;
use std::io::{self, Read};

use faber_emitter_api::{InProcessEmitter, PluginOutput};

use crate::document::{
    DirectProgram, EmitError, emit_amd_document, emit_direct_document, emit_llvm_module,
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

    fn invoke(&self, args: &[String], stdin: &mut dyn Read) -> PluginOutput {
        run(args, stdin)
    }
}

fn refuse(refusal: &Refusal, code: u8) -> PluginOutput {
    let mut line = refusal.to_json_line();
    line.push('\n');
    PluginOutput::err(i32::from(code), line.into_bytes())
}

fn emit_error_code(error: &EmitError) -> u8 {
    match error {
        EmitError::Document(_) => EXIT_DATA_ERROR,
        EmitError::Print { .. } => EXIT_TARGET_REFUSAL,
    }
}

fn read_input(path: &str, stdin: &mut dyn Read) -> io::Result<String> {
    if path == "-" {
        let mut buf = String::new();
        stdin.read_to_string(&mut buf)?;
        Ok(buf)
    } else {
        fs::read_to_string(path)
    }
}

fn finish_output(output: Option<&str>, bytes: Vec<u8>) -> PluginOutput {
    match output {
        Some(path) if path != "-" => match fs::write(path, bytes) {
            Ok(()) => PluginOutput::ok(Vec::new()),
            Err(err) => refuse(
                &Refusal::io(format!("failed to write output: {err}")),
                EXIT_IO_ERROR,
            ),
        },
        _ => PluginOutput::ok(bytes),
    }
}

fn run_emit(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let mut input: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut show_kir = false;
    let mut as_json = false;
    let mut direct = false;
    let mut hsaco = false;
    let mut device_libs: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                if i >= args.len() {
                    return refuse(
                        &Refusal::usage("missing path after `-o` / `--output`"),
                        EXIT_USAGE,
                    );
                }
                output = Some(&args[i]);
            }
            "--kir" => show_kir = true,
            "--json" => as_json = true,
            "--direct" => direct = true,
            "--hsaco" => hsaco = true,
            "--amd-device-libs" => {
                i += 1;
                if i >= args.len() {
                    return refuse(
                        &Refusal::usage("missing path after --amd-device-libs"),
                        EXIT_USAGE,
                    );
                }
                device_libs = Some(&args[i]);
            }
            arg => {
                if input.is_some() {
                    return refuse(
                        &Refusal::usage(format!("unexpected argument `{arg}`")),
                        EXIT_USAGE,
                    );
                }
                input = Some(arg);
            }
        }
        i += 1;
    }

    let input_path = input.unwrap_or("-");
    let document = match read_input(input_path, stdin) {
        Ok(text) => text,
        Err(err) => {
            return refuse(
                &Refusal::io(format!("failed to read `{input_path}`: {err}")),
                EXIT_IO_ERROR,
            );
        }
    };

    let invalid_hsaco_combo = hsaco && (direct || show_kir);
    let stray_device_libs = device_libs.is_some() && !hsaco;
    if invalid_hsaco_combo || stray_device_libs {
        return refuse(
            &Refusal::usage(
                "--hsaco requires LLVM output and cannot be combined with --direct or --kir; --amd-device-libs requires --hsaco",
            ),
            EXIT_USAGE,
        );
    }
    if direct && show_kir {
        return refuse(
            &Refusal::usage("--kir cannot be combined with --direct"),
            EXIT_USAGE,
        );
    }
    if hsaco && as_json {
        let programs = match emit_amd_document(&document) {
            Ok(programs) => programs,
            Err(err) => {
                let (refusal, _) = Refusal::from_emit_error(&err);
                return refuse(&refusal, emit_error_code(&err));
            }
        };
        let mut compiled = Vec::with_capacity(programs.len());
        for program in programs {
            let arch = program
                .target_id
                .strip_prefix("amdgcn-")
                .unwrap_or("gfx942");
            let bytes = match crate::amd::compile_amdgpu_to_code_object(
                &program.llvm_ir,
                arch,
                device_libs.map(std::path::Path::new),
            ) {
                Ok(bytes) => bytes,
                Err(err) => {
                    return refuse(
                        &Refusal::new(
                            "target_refusal",
                            "toolchain",
                            "amd_toolchain_error",
                            "hsaco",
                            err,
                        ),
                        EXIT_TARGET_REFUSAL,
                    );
                }
            };
            compiled.push(DirectProgram {
                name: program.name,
                target_id: program.target_id,
                hsaco: bytes,
                dispatch: program.dispatch,
            });
        }
        let rendered = match serde_json::to_vec_pretty(&compiled) {
            Ok(bytes) => bytes,
            Err(err) => {
                return refuse(
                    &Refusal::io(format!("failed to serialize output: {err}")),
                    EXIT_IO_ERROR,
                );
            }
        };
        return finish_output(output, rendered);
    }
    let rendered = if direct {
        emit_direct_document(&document).map(|mut programs| {
            if as_json {
                serde_json::to_vec_pretty(&programs)
            } else if programs.len() == 1 {
                Ok(programs.remove(0).hsaco)
            } else {
                Err(serde_json::Error::io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "direct output requires exactly one program; use --json for multiple programs",
                )))
            }
        })
    } else if as_json {
        emit_amd_document(&document).map(|programs| serde_json::to_vec_pretty(&programs))
    } else {
        emit_llvm_module(&document, show_kir).map(|text| Ok(text.into_bytes()))
    };
    let rendered = match rendered {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(err)) => {
            return refuse(
                &Refusal::io(format!("failed to serialize output: {err}")),
                EXIT_IO_ERROR,
            );
        }
        Err(err) => {
            let (refusal, _) = Refusal::from_emit_error(&err);
            return refuse(&refusal, emit_error_code(&err));
        }
    };

    let rendered = if hsaco {
        let text = match std::str::from_utf8(&rendered) {
            Ok(text) => text,
            Err(err) => {
                return refuse(
                    &Refusal::io(format!("invalid LLVM output: {err}")),
                    EXIT_IO_ERROR,
                );
            }
        };
        match crate::amd::compile_amdgpu_to_code_object(
            text,
            "gfx942",
            device_libs.map(std::path::Path::new),
        ) {
            Ok(bytes) => bytes,
            Err(err) => {
                return refuse(
                    &Refusal::new(
                        "target_refusal",
                        "toolchain",
                        "amd_toolchain_error",
                        "hsaco",
                        err,
                    ),
                    EXIT_TARGET_REFUSAL,
                );
            }
        }
    } else {
        rendered
    };

    finish_output(output, rendered)
}

fn run(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let Some(cmd) = args.first().map(String::as_str) else {
        return refuse(
            &Refusal::usage(
                "usage: faber-emit-amd <capabilities | emit [path|-] [-o path] [--kir] [--json] [--direct | --hsaco [--amd-device-libs path]]>",
            ),
            EXIT_USAGE,
        );
    };

    match cmd {
        "capabilities" | "--capabilities" => match capabilities_json() {
            Ok(mut json) => {
                json.push('\n');
                PluginOutput::ok(json.into_bytes())
            }
            Err(err) => refuse(
                &Refusal::io(format!("failed to serialize capabilities: {err}")),
                EXIT_IO_ERROR,
            ),
        },
        "emit" => run_emit(&args[1..], stdin),
        other => refuse(
            &Refusal::usage(format!(
                "unknown subcommand `{other}`; expected `capabilities` or `emit`"
            )),
            EXIT_USAGE,
        ),
    }
}
