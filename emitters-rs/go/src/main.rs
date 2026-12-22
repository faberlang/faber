//! CLI entrypoint for the standalone `faber-emit-go` HIR emitter plugin.

use faber_emit_go::document::emit_go_document;
use faber_emit_go::protocol::{
    EXIT_IO_ERROR, EXIT_USAGE, Refusal, capabilities_json, write_refusal,
};
use serde::Serialize;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;

#[derive(Serialize)]
struct JsonEmitOutput {
    target: &'static str,
    code: String,
}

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
    let mut as_json = false;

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
            "--json" => as_json = true,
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
    let emitted = if input_path != "-" && Path::new(input_path).is_dir() {
        faber_emit_go::package::emit_package(Path::new(input_path))
    } else {
        match read_input(input_path) {
            Ok(text) => emit_go_document(&text),
            Err(err) => {
                write_refusal(&Refusal::io(format!(
                    "failed to read `{input_path}`: {err}"
                )));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        }
    };
    let emitted = match emitted {
        Ok(out) => out,
        Err(err) => {
            let (refusal, code) = Refusal::from_emit_error(&err);
            write_refusal(&refusal);
            return code;
        }
    };

    let rendered = if as_json {
        let payload = JsonEmitOutput {
            target: "go",
            code: emitted.code,
        };
        match serde_json::to_string_pretty(&payload) {
            Ok(text) => format!("{text}\n"),
            Err(err) => {
                write_refusal(&Refusal::io(format!("failed to serialize output: {err}")));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        }
    } else {
        emitted.code
    };

    match write_output(output, &rendered) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            write_refusal(&Refusal::io(format!("failed to write output: {err}")));
            ExitCode::from(EXIT_IO_ERROR)
        }
    }
}

fn run_build(args: &[String]) -> ExitCode {
    let mut input = "-";
    let mut output = None;
    let mut seen_input = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "-o" || arg == "--output" {
            let Some(path) = iter.next() else {
                write_refusal(&Refusal::usage("missing output path"));
                return ExitCode::from(EXIT_USAGE);
            };
            output = Some(path.as_str());
        } else if !seen_input {
            input = arg;
            seen_input = true;
        } else {
            write_refusal(&Refusal::usage(format!("unexpected argument `{arg}`")));
            return ExitCode::from(EXIT_USAGE);
        }
    }
    let bytes = if input != "-" && Path::new(input).is_dir() {
        let plan = match faber_emit_go::package::emit_package_plan(Path::new(input)) {
            Ok(plan) => plan,
            Err(e) => {
                let (refusal, code) = Refusal::from_emit_error(&e);
                write_refusal(&refusal);
                return code;
            }
        };
        match faber_emit_go::build::build_modules(&plan.entry_code, &plan.modules) {
            Ok(bytes) => bytes,
            Err(e) => {
                write_refusal(&Refusal::build("go_build_failed", "build", e));
                return ExitCode::from(70);
            }
        }
    } else {
        let text = match read_input(input) {
            Ok(text) => text,
            Err(e) => {
                write_refusal(&Refusal::io(e.to_string()));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        };
        let emitted = match emit_go_document(&text) {
            Ok(out) => out,
            Err(e) => {
                let (refusal, code) = Refusal::from_emit_error(&e);
                write_refusal(&refusal);
                return code;
            }
        };
        match faber_emit_go::build::build(&emitted.code) {
            Ok(bytes) => bytes,
            Err(e) => {
                write_refusal(&Refusal::build("go_build_failed", "build", e));
                return ExitCode::from(70);
            }
        }
    };
    let result = match output {
        Some(path) if path != "-" => fs::write(path, &bytes).and_then(|()| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
            }
            Ok(())
        }),
        _ => io::stdout().write_all(&bytes),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            write_refusal(&Refusal::io(e.to_string()));
            ExitCode::from(EXIT_IO_ERROR)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        write_refusal(&Refusal::usage(
            "usage: faber-emit-go <capabilities | emit [path|dir|-] [-o path] [--json] | build [path|dir|-] [-o path]>",
        ));
        return ExitCode::from(EXIT_USAGE);
    };

    match cmd {
        "capabilities" | "--capabilities" => {
            println!("{}", capabilities_json());
            ExitCode::SUCCESS
        }
        "emit" => run_emit(&args[1..]),
        "build" => run_build(&args[1..]),
        other => {
            write_refusal(&Refusal::usage(format!(
                "unknown subcommand `{other}`; expected `capabilities`, `emit`, or `build`"
            )));
            ExitCode::from(EXIT_USAGE)
        }
    }
}
