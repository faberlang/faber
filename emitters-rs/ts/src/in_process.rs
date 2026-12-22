//! In-process `faber-emit-ts` HIR emitter plugin implementation.

use std::fs;
use std::io::Read;
use std::path::Path;

use faber_emitter_api::{InProcessEmitter, PluginOutput};

use crate::document::decode_hir_document;
use crate::node_artifact;
use crate::package::{
    emit_package_source, emit_single_unit, plan_package_modules, plan_single_unit,
};
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_USAGE, Refusal,
    capabilities_json,
};

/// In-process emitter library handle for the `ts` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "ts"
    }

    fn invoke(&self, args: &[String], stdin: &mut dyn Read) -> PluginOutput {
        run(args, stdin)
    }
}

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

fn refusal_code(refusal: &Refusal) -> u8 {
    match refusal.category.as_str() {
        "usage" => EXIT_USAGE,
        "io" => EXIT_IO_ERROR,
        "target_refusal" | "not_yet" => EXIT_TARGET_REFUSAL,
        "build" => EXIT_BUILD_ERROR,
        _ => EXIT_DATA_ERROR,
    }
}

fn refuse(refusal: &Refusal) -> PluginOutput {
    let mut line = refusal.to_json_line();
    line.push('\n');
    PluginOutput::err(i32::from(refusal_code(refusal)), line.into_bytes())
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

fn read_input_text(input: Option<&str>, stdin: &mut dyn Read) -> Result<String, Refusal> {
    match input {
        None | Some("-") => {
            let mut buf = String::new();
            stdin
                .read_to_string(&mut buf)
                .map_err(|err| Refusal::io(format!("failed to read stdin: {err}")))?;
            Ok(buf)
        }
        Some(path) => fs::read_to_string(path)
            .map_err(|err| Refusal::io(format!("failed to read `{path}`: {err}"))),
    }
}

fn finish_output(output: Option<&str>, bytes: Vec<u8>, executable: bool) -> PluginOutput {
    match output {
        None | Some("-") => PluginOutput::ok(bytes),
        Some(path) => {
            if let Some(parent) = Path::new(path).parent()
                && !parent.as_os_str().is_empty()
                && let Err(err) = fs::create_dir_all(parent)
            {
                return refuse(&Refusal::io(format!(
                    "failed to create output directory `{}`: {err}",
                    parent.display()
                )));
            }
            if let Err(err) = fs::write(path, &bytes) {
                return refuse(&Refusal::io(format!("failed to write `{path}`: {err}")));
            }
            #[cfg(unix)]
            if executable {
                use std::os::unix::fs::PermissionsExt;
                if let Err(err) = fs::set_permissions(path, fs::Permissions::from_mode(0o755)) {
                    return refuse(&Refusal::io(format!("failed to chmod `{path}`: {err}")));
                }
            }
            PluginOutput::ok(Vec::new())
        }
    }
}

fn run_emit(
    input: Option<&str>,
    output: Option<&str>,
    json: bool,
    stdin: &mut dyn Read,
) -> PluginOutput {
    let source = if let Some(path) = input
        && path != "-"
        && Path::new(path).is_dir()
    {
        match emit_package_source(Path::new(path)) {
            Ok(code) => code,
            Err(refusal) => return refuse(&refusal),
        }
    } else {
        let text = match read_input_text(input, stdin) {
            Ok(text) => text,
            Err(refusal) => return refuse(&refusal),
        };
        let unit = match decode_hir_document(&text) {
            Ok(unit) => unit,
            Err(err) => return refuse(&Refusal::from_document_error(&err)),
        };
        match emit_single_unit(&unit) {
            Ok(code) => code,
            Err(refusal) => return refuse(&refusal),
        }
    };

    let payload = if json {
        match serde_json::to_string(&serde_json::json!({ "code": source })) {
            Ok(mut serialized) => {
                serialized.push('\n');
                serialized
            }
            Err(err) => return refuse(&Refusal::io(format!("failed to serialize json: {err}"))),
        }
    } else {
        source
    };

    finish_output(output, payload.into_bytes(), false)
}

fn run_build(input: Option<&str>, output: Option<&str>, stdin: &mut dyn Read) -> PluginOutput {
    let plan = if let Some(path) = input
        && path != "-"
        && Path::new(path).is_dir()
    {
        match plan_package_modules(Path::new(path)) {
            Ok(plan) => plan,
            Err(refusal) => return refuse(&refusal),
        }
    } else {
        let text = match read_input_text(input, stdin) {
            Ok(text) => text,
            Err(refusal) => return refuse(&refusal),
        };
        let unit = match decode_hir_document(&text) {
            Ok(unit) => unit,
            Err(err) => return refuse(&Refusal::from_document_error(&err)),
        };
        match plan_single_unit(&unit) {
            Ok(plan) => plan,
            Err(refusal) => return refuse(&refusal),
        }
    };

    let artifact = match node_artifact::build_modules(&plan.entry_url, &plan.modules) {
        Ok(script) => script,
        Err(msg) => return refuse(&Refusal::build("ts_build_failed", "build", msg)),
    };

    finish_output(output, artifact.into_bytes(), true)
}

fn run(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    match parse_args(args) {
        Ok(Command::Capabilities) => {
            let mut json = capabilities_json();
            json.push('\n');
            PluginOutput::ok(json.into_bytes())
        }
        Ok(Command::Help) => PluginOutput::ok(format!("{USAGE}\n").into_bytes()),
        Ok(Command::Version) => PluginOutput::ok(
            format!("{} {}\n", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")).into_bytes(),
        ),
        Ok(Command::Emit {
            input,
            output,
            json,
        }) => run_emit(input.as_deref(), output.as_deref(), json, stdin),
        Ok(Command::Build { input, output }) => {
            run_build(input.as_deref(), output.as_deref(), stdin)
        }
        Err(msg) => refuse(&Refusal::usage(msg)),
    }
}
