//! CLI entrypoint for the standalone `faber-emit-metal` KIR emitter plugin.

use faber_emit_metal::document::{
    emit_metal_document_with_taken, emit_metal_module_with_taken, emit_msl_module,
};
use faber_emit_metal::protocol::{
    EXIT_IO_ERROR, EXIT_USAGE, Refusal, capabilities_json, write_refusal,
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

fn write_output(output: Option<&str>, text: &str) -> io::Result<()> {
    match output {
        Some(path) if path != "-" => fs::write(path, text),
        _ => io::stdout().write_all(text.as_bytes()),
    }
}

fn run_emit(args: &[String]) -> ExitCode {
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
                    write_refusal(&Refusal::usage("missing path after `-o` / `--output`"));
                    return ExitCode::from(EXIT_USAGE);
                }
                output = Some(&args[i]);
            }
            "--taken" => {
                i += 1;
                if i >= args.len() {
                    write_refusal(&Refusal::usage("missing entry name after `--taken`"));
                    return ExitCode::from(EXIT_USAGE);
                }
                taken.push(args[i].clone());
            }
            "--kir" => show_kir = true,
            "--json" => as_json = true,
            "--module" => as_module = true,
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
            write_refusal(&Refusal::io(format!("failed to serialize output: {err}")));
            return ExitCode::from(EXIT_IO_ERROR);
        }
        Err(err) => {
            let (refusal, code) = Refusal::from_emit_error(&err);
            write_refusal(&refusal);
            return code;
        }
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
            "usage: faber-emit-metal <capabilities | emit [path|-] [-o path] [--kir] [--json] [--module] [--taken name]>",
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
