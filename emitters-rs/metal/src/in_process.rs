//! In-process `faber-emit-metal` KIR emitter plugin implementation.

use std::fs;
use std::io::{self, Read};

use faber_emitter_api::{InProcessEmitter, PluginOutput};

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

fn finish_output(output: Option<&str>, text: String) -> PluginOutput {
    match output {
        Some(path) if path != "-" => match fs::write(path, text) {
            Ok(()) => PluginOutput::ok(Vec::new()),
            Err(err) => refuse(
                &Refusal::io(format!("failed to write output: {err}")),
                EXIT_IO_ERROR,
            ),
        },
        _ => PluginOutput::ok(text.into_bytes()),
    }
}

fn run_emit(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let mut input: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut show_kir = false;
    let mut as_json = false;
    let mut as_module = false;
    let mut taken: Vec<String> = Vec::new();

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
            "--taken" => {
                i += 1;
                if i >= args.len() {
                    return refuse(
                        &Refusal::usage("missing entry name after `--taken`"),
                        EXIT_USAGE,
                    );
                }
                taken.push(args[i].clone());
            }
            "--kir" => show_kir = true,
            "--json" => as_json = true,
            "--module" => as_module = true,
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

    let rendered = if as_json && as_module {
        emit_metal_module_with_taken(&document, &taken)
            .map(|module| serde_json::to_string_pretty(&module).map(|text| format!("{text}\n")))
    } else if as_json {
        emit_metal_document_with_taken(&document, &taken)
            .map(|programs| serde_json::to_string_pretty(&programs).map(|text| format!("{text}\n")))
    } else {
        emit_msl_module(&document, show_kir).map(Ok)
    };
    let rendered = match rendered {
        Ok(Ok(text)) => text,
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

    finish_output(output, rendered)
}

fn run(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let Some(cmd) = args.first().map(String::as_str) else {
        return refuse(
            &Refusal::usage(
                "usage: faber-emit-metal <capabilities | emit [path|-] [-o path] [--kir] [--json] [--module] [--taken name]>",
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
