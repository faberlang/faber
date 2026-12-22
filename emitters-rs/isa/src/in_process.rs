//! In-process `faber-emit-isa` LIR emitter plugin implementation.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use faber_emitter_api::{InProcessEmitter, PluginOutput};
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

    fn invoke(&self, args: &[String], stdin: &mut dyn Read) -> PluginOutput {
        run(args, stdin)
    }
}

fn refuse(refusal: &Refusal, code: u8) -> PluginOutput {
    let line = serde_json::to_string(refusal).unwrap_or_else(|err| {
        format!(
            "{{\"kind\":\"internal\",\"category\":\"internal\",\"issue\":\"isa_refusal_serialize_error\",\"target\":\"isa\",\"shape\":\"protocol\",\"message\":\"{err}\"}}"
        )
    });
    PluginOutput::err(i32::from(code), format!("{line}\n").into_bytes())
}

fn doc_error_code(err: &DocumentError) -> u8 {
    match err {
        DocumentError::MissingSection(_)
        | DocumentError::Codec(_)
        | DocumentError::Validation(_) => EXIT_DATA_ERROR,
        DocumentError::Capability(_) | DocumentError::Lower { .. } => EXIT_TARGET_REFUSAL,
    }
}

fn run(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    match args.first().map(String::as_str) {
        Some("capabilities") => {
            let mut json = capabilities_json();
            json.push('\n');
            PluginOutput::ok(json.into_bytes())
        }
        Some("emit") => run_emit(&args[1..], stdin),
        Some("build") => run_build(&args[1..], stdin),
        Some(other) => {
            let (r, _) = Refusal::usage(format!("unknown subcommand `{other}`"));
            refuse(&r, EXIT_USAGE)
        }
        None => {
            let (r, _) = Refusal::usage("expected subcommand: `capabilities`, `emit`, or `build`");
            refuse(&r, EXIT_USAGE)
        }
    }
}

fn run_emit(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut asm_mode = false;
    let mut opt = OptLevel::Basic;
    let mut arch = TargetArch::host_default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--asm" => asm_mode = true,
            "--opt=none" => opt = OptLevel::None,
            "--opt=basic" => opt = OptLevel::Basic,
            "--opt" => {
                i += 1;
                if i >= args.len() {
                    let (r, _) = Refusal::usage("`--opt` requires a value (`none` or `basic`)");
                    return refuse(&r, EXIT_USAGE);
                }
                match args[i].as_str() {
                    "none" => opt = OptLevel::None,
                    "basic" => opt = OptLevel::Basic,
                    other => {
                        let (r, _) = Refusal::usage(format!("unsupported `--opt` value `{other}`"));
                        return refuse(&r, EXIT_USAGE);
                    }
                }
            }
            "--arch" => {
                i += 1;
                if i >= args.len() {
                    let (r, _) = Refusal::usage("`--arch` requires a target triple");
                    return refuse(&r, EXIT_USAGE);
                }
                match TargetArch::parse(&args[i]) {
                    Some(t) => arch = t,
                    None => {
                        let (r, _) = Refusal::usage(format!(
                            "unsupported `--arch` value `{}` (expected `aarch64-apple-darwin` or `x86_64-unknown-linux-gnu`)",
                            args[i]
                        ));
                        return refuse(&r, EXIT_USAGE);
                    }
                }
            }
            arg if arg.starts_with("--arch=") => {
                let val = &arg["--arch=".len()..];
                match TargetArch::parse(val) {
                    Some(t) => arch = t,
                    None => {
                        let (r, _) = Refusal::usage(format!(
                            "unsupported `--arch` value `{val}` (expected `aarch64-apple-darwin` or `x86_64-unknown-linux-gnu`)"
                        ));
                        return refuse(&r, EXIT_USAGE);
                    }
                }
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    let (r, _) = Refusal::usage("`-o` requires a path");
                    return refuse(&r, EXIT_USAGE);
                }
                output_path = Some(PathBuf::from(&args[i]));
            }
            arg if !arg.starts_with('-') || arg == "-" => {
                input_path = Some(arg.to_owned());
            }
            other => {
                let (r, _) = Refusal::usage(format!("unknown flag `{other}`"));
                return refuse(&r, EXIT_USAGE);
            }
        }
        i += 1;
    }

    let input = match read_input(input_path.as_deref(), stdin) {
        Ok(s) => s,
        Err((r, code)) => return refuse(&r, code),
    };

    let (_program, compiled) = match compile_for_target(&input, arch, opt) {
        Ok(v) => v,
        Err(err) => {
            let (r, _) = Refusal::from_document_error(&err);
            return refuse(&r, doc_error_code(&err));
        }
    };

    let bytes = if asm_mode {
        let mut s = compiled.asm;
        s.push('\n');
        s.into_bytes()
    } else {
        compiled.obj_bytes
    };

    write_output(output_path.as_deref(), bytes)
}

fn run_build(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut opt = OptLevel::Basic;
    let mut arch = TargetArch::host_default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--opt=none" => opt = OptLevel::None,
            "--opt=basic" => opt = OptLevel::Basic,
            "--opt" => {
                i += 1;
                if i >= args.len() {
                    let (r, _) = Refusal::usage("`--opt` requires a value (`none` or `basic`)");
                    return refuse(&r, EXIT_USAGE);
                }
                match args[i].as_str() {
                    "none" => opt = OptLevel::None,
                    "basic" => opt = OptLevel::Basic,
                    other => {
                        let (r, _) = Refusal::usage(format!("unsupported `--opt` value `{other}`"));
                        return refuse(&r, EXIT_USAGE);
                    }
                }
            }
            "--arch" => {
                i += 1;
                if i >= args.len() {
                    let (r, _) = Refusal::usage("`--arch` requires a target triple");
                    return refuse(&r, EXIT_USAGE);
                }
                match TargetArch::parse(&args[i]) {
                    Some(t) => arch = t,
                    None => {
                        let (r, _) =
                            Refusal::usage(format!("unsupported `--arch` value `{}`", args[i]));
                        return refuse(&r, EXIT_USAGE);
                    }
                }
            }
            arg if arg.starts_with("--arch=") => {
                let val = &arg["--arch=".len()..];
                match TargetArch::parse(val) {
                    Some(t) => arch = t,
                    None => {
                        let (r, _) = Refusal::usage(format!("unsupported `--arch` value `{val}`"));
                        return refuse(&r, EXIT_USAGE);
                    }
                }
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    let (r, _) = Refusal::usage("`-o` requires a path");
                    return refuse(&r, EXIT_USAGE);
                }
                output_path = Some(PathBuf::from(&args[i]));
            }
            arg if !arg.starts_with('-') || arg == "-" => {
                input_path = Some(arg.to_owned());
            }
            other => {
                let (r, _) = Refusal::usage(format!("unknown flag `{other}`"));
                return refuse(&r, EXIT_USAGE);
            }
        }
        i += 1;
    }

    let input = match read_input(input_path.as_deref(), stdin) {
        Ok(s) => s,
        Err((r, code)) => return refuse(&r, code),
    };

    let exe_bytes = match build_executable_bytes_for_target(&input, arch, opt) {
        Ok(b) => b,
        Err(msg) => {
            let (r, _) = Refusal::io(msg);
            return refuse(&r, EXIT_IO_ERROR);
        }
    };

    write_output(output_path.as_deref(), exe_bytes)
}

fn read_input(path: Option<&str>, stdin: &mut dyn Read) -> Result<String, (Refusal, u8)> {
    match path {
        None | Some("-") => {
            let mut buf = String::new();
            stdin.read_to_string(&mut buf).map_err(|e| {
                let (r, _) = Refusal::io(format!("read stdin: {e}"));
                (r, EXIT_IO_ERROR)
            })?;
            Ok(buf)
        }
        Some(p) => fs::read_to_string(p).map_err(|e| {
            let (r, _) = Refusal::io(format!("read `{p}`: {e}"));
            (r, EXIT_IO_ERROR)
        }),
    }
}

fn write_output(path: Option<&Path>, bytes: Vec<u8>) -> PluginOutput {
    match path {
        Some(p) => match fs::write(p, &bytes) {
            Ok(()) => PluginOutput::ok(Vec::new()),
            Err(e) => {
                let (r, _) = Refusal::io(format!("write `{}`: {e}", p.display()));
                refuse(&r, EXIT_IO_ERROR)
            }
        },
        None => PluginOutput::ok(bytes),
    }
}
