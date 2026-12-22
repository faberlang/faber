//! `faber-emit-ts` external emitter and Node builder plugin CLI.
//!
//! Subcommands:
//!   faber-emit-ts capabilities
//!   faber-emit-ts emit [--json] [-o <path>] [<input-file-or-package-dir> | -]
//!   faber-emit-ts build [-o <path>] [<input-file-or-package-dir> | -]

use faber_emit_ts::document::decode_hir_document;
use faber_emit_ts::node_artifact;
use faber_emit_ts::package::{
    emit_package_source, emit_single_unit, plan_package_modules, plan_single_unit,
};
use faber_emit_ts::protocol::{
    EXIT_BUILD_ERROR, EXIT_IO_ERROR, EXIT_USAGE, Refusal, capabilities_json, write_refusal,
};
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  faber-emit-ts capabilities
  faber-emit-ts emit [--json] [-o <path>] [<path-or-package-dir> | -]
  faber-emit-ts build [-o <path>] [<path-or-package-dir> | -]";

enum Command {
    Capabilities,
    Help,
    Version,
    Emit {
        input: Option<String>,
        output: Option<String>,
        json: bool,
    },
    Build {
        input: Option<String>,
        output: Option<String>,
    },
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    let Some(first) = args.first().map(String::as_str) else {
        return Err(USAGE.to_owned());
    };
    match first {
        "capabilities" | "--capabilities" => {
            if args.len() > 1 {
                return Err(format!("unexpected arguments after `{first}`\n{USAGE}"));
            }
            Ok(Command::Capabilities)
        }
        "-h" | "--help" | "help" => Ok(Command::Help),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "emit" => parse_emit_args(&args[1..]),
        "build" => parse_build_args(&args[1..]),
        other => Err(format!("unknown subcommand `{other}`\n{USAGE}")),
    }
}

fn parse_emit_args(rest: &[String]) -> Result<Command, String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut json = false;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--json" => json = true,
            "-o" | "--output" => {
                i += 1;
                let Some(val) = rest.get(i) else {
                    return Err("expected a path after `-o` / `--output`".to_owned());
                };
                if output.replace(val.clone()).is_some() {
                    return Err("multiple `-o` / `--output` paths provided".to_owned());
                }
            }
            "-h" | "--help" => return Ok(Command::Help),
            arg if arg.starts_with('-') && arg != "-" => {
                return Err(format!("unknown option `{arg}`\n{USAGE}"));
            }
            path => {
                if input.replace(path.to_owned()).is_some() {
                    return Err(format!("unexpected extra input argument `{path}`\n{USAGE}"));
                }
            }
        }
        i += 1;
    }
    Ok(Command::Emit {
        input,
        output,
        json,
    })
}

fn parse_build_args(rest: &[String]) -> Result<Command, String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                let Some(val) = rest.get(i) else {
                    return Err("expected a path after `-o` / `--output`".to_owned());
                };
                if output.replace(val.clone()).is_some() {
                    return Err("multiple `-o` / `--output` paths provided".to_owned());
                }
            }
            "-h" | "--help" => return Ok(Command::Help),
            arg if arg.starts_with('-') && arg != "-" => {
                return Err(format!("unknown option `{arg}`\n{USAGE}"));
            }
            path => {
                if input.replace(path.to_owned()).is_some() {
                    return Err(format!("unexpected extra input argument `{path}`\n{USAGE}"));
                }
            }
        }
        i += 1;
    }
    Ok(Command::Build { input, output })
}

fn read_input_text(input: Option<&str>) -> Result<String, Refusal> {
    match input {
        None | Some("-") => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|err| Refusal::io(format!("failed to read stdin: {err}")))?;
            Ok(buf)
        }
        Some(path) => fs::read_to_string(path)
            .map_err(|err| Refusal::io(format!("failed to read `{path}`: {err}"))),
    }
}

fn write_output(output: Option<&str>, bytes: &[u8], executable: bool) -> Result<(), Refusal> {
    match output {
        None | Some("-") => io::stdout()
            .write_all(bytes)
            .map_err(|err| Refusal::io(format!("failed to write stdout: {err}"))),
        Some(path) => {
            if let Some(parent) = Path::new(path).parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|err| {
                    Refusal::io(format!(
                        "failed to create output directory `{}`: {err}",
                        parent.display()
                    ))
                })?;
            }
            fs::write(path, bytes)
                .map_err(|err| Refusal::io(format!("failed to write `{path}`: {err}")))?;
            #[cfg(unix)]
            if executable {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(path, fs::Permissions::from_mode(0o755))
                    .map_err(|err| Refusal::io(format!("failed to chmod `{path}`: {err}")))?;
            }
            Ok(())
        }
    }
}

fn run_emit(input: Option<&str>, output: Option<&str>, json: bool) -> ExitCode {
    let source = if let Some(path) = input
        && path != "-"
        && Path::new(path).is_dir()
    {
        match emit_package_source(Path::new(path)) {
            Ok(code) => code,
            Err(refusal) => {
                let code = refusal.exit_code();
                write_refusal(&refusal);
                return code;
            }
        }
    } else {
        let text = match read_input_text(input) {
            Ok(text) => text,
            Err(refusal) => {
                write_refusal(&refusal);
                return ExitCode::from(EXIT_IO_ERROR);
            }
        };
        let unit = match decode_hir_document(&text) {
            Ok(unit) => unit,
            Err(err) => {
                let refusal = Refusal::from_document_error(&err);
                let code = refusal.exit_code();
                write_refusal(&refusal);
                return code;
            }
        };
        match emit_single_unit(&unit) {
            Ok(code) => code,
            Err(refusal) => {
                let code = refusal.exit_code();
                write_refusal(&refusal);
                return code;
            }
        }
    };

    let payload = if json {
        match serde_json::to_string(&serde_json::json!({ "code": source })) {
            Ok(mut serialized) => {
                serialized.push('\n');
                serialized
            }
            Err(err) => {
                write_refusal(&Refusal::io(format!("failed to serialize json: {err}")));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        }
    } else {
        source
    };

    if let Err(refusal) = write_output(output, payload.as_bytes(), false) {
        write_refusal(&refusal);
        return ExitCode::from(EXIT_IO_ERROR);
    }
    ExitCode::SUCCESS
}

fn run_build(input: Option<&str>, output: Option<&str>) -> ExitCode {
    let plan = if let Some(path) = input
        && path != "-"
        && Path::new(path).is_dir()
    {
        match plan_package_modules(Path::new(path)) {
            Ok(plan) => plan,
            Err(refusal) => {
                let code = refusal.exit_code();
                write_refusal(&refusal);
                return code;
            }
        }
    } else {
        let text = match read_input_text(input) {
            Ok(text) => text,
            Err(refusal) => {
                write_refusal(&refusal);
                return ExitCode::from(EXIT_IO_ERROR);
            }
        };
        let unit = match decode_hir_document(&text) {
            Ok(unit) => unit,
            Err(err) => {
                let refusal = Refusal::from_document_error(&err);
                let code = refusal.exit_code();
                write_refusal(&refusal);
                return code;
            }
        };
        match plan_single_unit(&unit) {
            Ok(plan) => plan,
            Err(refusal) => {
                let code = refusal.exit_code();
                write_refusal(&refusal);
                return code;
            }
        }
    };

    let artifact = match node_artifact::build_modules(&plan.entry_url, &plan.modules) {
        Ok(script) => script,
        Err(msg) => {
            write_refusal(&Refusal::build("ts_build_failed", "build", msg));
            return ExitCode::from(EXIT_BUILD_ERROR);
        }
    };

    if let Err(refusal) = write_output(output, artifact.as_bytes(), true) {
        write_refusal(&refusal);
        return ExitCode::from(EXIT_IO_ERROR);
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(Command::Capabilities) => {
            println!("{}", capabilities_json());
            ExitCode::SUCCESS
        }
        Ok(Command::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Command::Version) => {
            println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(Command::Emit {
            input,
            output,
            json,
        }) => run_emit(input.as_deref(), output.as_deref(), json),
        Ok(Command::Build { input, output }) => run_build(input.as_deref(), output.as_deref()),
        Err(msg) => {
            write_refusal(&Refusal::usage(msg));
            ExitCode::from(EXIT_USAGE)
        }
    }
}
