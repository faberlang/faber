//! CLI entrypoint for the standalone `faber-emit-amd` KIR emitter plugin.

use faber_emit_amd::document::{
    DirectProgram, emit_amd_document, emit_direct_document, emit_llvm_module,
};
use faber_emit_amd::protocol::{
    EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal, capabilities_json, write_refusal,
};
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::process::ExitCode;

fn read_input(path: &str) -> io::Result<String> {
    if path == "-" {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        Ok(buf)
    } else {
        fs::read_to_string(path)
    }
}

fn write_output(output: Option<&str>, text: &[u8]) -> io::Result<()> {
    match output {
        Some(path) if path != "-" => fs::write(path, text),
        _ => io::stdout().write_all(text),
    }
}

fn run_emit(args: &[String]) -> ExitCode {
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
                    write_refusal(&Refusal::usage("missing path after `-o` / `--output`"));
                    return ExitCode::from(EXIT_USAGE);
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
                    write_refusal(&Refusal::usage("missing path after --amd-device-libs"));
                    return ExitCode::from(EXIT_USAGE);
                }
                device_libs = Some(&args[i]);
            }
            arg => {
                if input.is_some() {
                    write_refusal(&Refusal::usage(format!("unexpected argument `{arg}`")));
                    return ExitCode::from(EXIT_USAGE);
                }
                input = Some(arg);
            }
        }
        i += 1;
    }

    let input_path = input.unwrap_or("-");
    let document = match read_input(input_path) {
        Ok(text) => text,
        Err(err) => {
            write_refusal(&Refusal::io(format!(
                "failed to read `{input_path}`: {err}"
            )));
            return ExitCode::from(EXIT_IO_ERROR);
        }
    };

    let invalid_hsaco_combo = hsaco && (direct || show_kir);
    let stray_device_libs = device_libs.is_some() && !hsaco;
    if invalid_hsaco_combo || stray_device_libs {
        write_refusal(&Refusal::usage(
            "--hsaco requires LLVM output and cannot be combined with --direct or --kir; --amd-device-libs requires --hsaco",
        ));
        return ExitCode::from(EXIT_USAGE);
    }
    if direct && show_kir {
        write_refusal(&Refusal::usage("--kir cannot be combined with --direct"));
        return ExitCode::from(EXIT_USAGE);
    }
    if hsaco && as_json {
        let programs = match emit_amd_document(&document) {
            Ok(programs) => programs,
            Err(err) => {
                let (refusal, code) = Refusal::from_emit_error(&err);
                write_refusal(&refusal);
                return code;
            }
        };
        let mut compiled = Vec::with_capacity(programs.len());
        for program in programs {
            let arch = program
                .target_id
                .strip_prefix("amdgcn-")
                .unwrap_or("gfx942");
            let bytes = match faber_emit_amd::amd::compile_amdgpu_to_code_object(
                &program.llvm_ir,
                arch,
                device_libs.map(std::path::Path::new),
            ) {
                Ok(bytes) => bytes,
                Err(err) => {
                    write_refusal(&Refusal::new(
                        "target_refusal",
                        "toolchain",
                        "amd_toolchain_error",
                        "hsaco",
                        err,
                    ));
                    return ExitCode::from(EXIT_TARGET_REFUSAL);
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
                write_refusal(&Refusal::io(format!("failed to serialize output: {err}")));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        };
        return match write_output(output, &rendered) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                write_refusal(&Refusal::io(format!("failed to write output: {err}")));
                ExitCode::from(EXIT_IO_ERROR)
            }
        };
    }
    let rendered = if direct {
        emit_direct_document(&document).map(|mut programs| {
            if as_json {
                serde_json::to_vec_pretty(&programs)
            } else if programs.len() == 1 {
                Ok(programs.remove(0).hsaco)
            } else {
                // Multiple code objects cannot be concatenated into one valid image.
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
        Ok(Ok(text)) => text,
        Ok(Err(err)) => {
            write_refusal(&Refusal::io(format!("failed to serialize output: {err}")));
            return ExitCode::from(EXIT_IO_ERROR);
        }
        Err(err) => {
            let (refusal, code) = Refusal::from_emit_error(&err);
            write_refusal(&refusal);
            return code;
        }
    };

    let rendered = if hsaco {
        let text = match std::str::from_utf8(&rendered) {
            Ok(text) => text,
            Err(err) => {
                write_refusal(&Refusal::io(format!("invalid LLVM output: {err}")));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        };
        match faber_emit_amd::amd::compile_amdgpu_to_code_object(
            text,
            "gfx942",
            device_libs.map(std::path::Path::new),
        ) {
            Ok(bytes) => bytes,
            Err(err) => {
                write_refusal(&Refusal::new(
                    "target_refusal",
                    "toolchain",
                    "amd_toolchain_error",
                    "hsaco",
                    err,
                ));
                return ExitCode::from(EXIT_TARGET_REFUSAL);
            }
        }
    } else {
        rendered
    };

    match write_output(output, &rendered) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            write_refusal(&Refusal::io(format!("failed to write output: {err}")));
            ExitCode::from(EXIT_IO_ERROR)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        write_refusal(&Refusal::usage(
            "usage: faber-emit-amd <capabilities | emit [path|-] [-o path] [--kir] [--json] [--direct | --hsaco [--amd-device-libs path]]>",
        ));
        return ExitCode::from(EXIT_USAGE);
    };

    match cmd {
        "capabilities" | "--capabilities" => match capabilities_json() {
            Ok(json) => {
                println!("{json}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                write_refusal(&Refusal::io(format!(
                    "failed to serialize capabilities: {err}"
                )));
                ExitCode::from(EXIT_IO_ERROR)
            }
        },
        "emit" => run_emit(&args[1..]),
        other => {
            write_refusal(&Refusal::usage(format!(
                "unknown subcommand `{other}`; expected `capabilities` or `emit`"
            )));
            ExitCode::from(EXIT_USAGE)
        }
    }
}
