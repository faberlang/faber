//! In-process `faber-emit-c` HIR emitter plugin implementation.

use std::fs;
use std::io::{self, Read};
use std::path::Path;

use faber_emitter_api::{InProcessEmitter, PluginOutput};
use serde::Serialize;

use crate::build::{BuildError, build_c_document, build_c_package_dir};
use crate::document::{EmitError, emit_c_document};
use crate::package::emit_c_package_dir;
use crate::protocol::{
    EXIT_BUILD_ERROR, EXIT_DATA_ERROR, EXIT_IO_ERROR, EXIT_TARGET_REFUSAL, EXIT_UNAVAILABLE,
    EXIT_USAGE, Refusal, capabilities_json,
};

/// In-process emitter library handle for the `c` target.
pub struct Emitter;

impl InProcessEmitter for Emitter {
    fn target(&self) -> &'static str {
        "c"
    }

    fn invoke(&self, args: &[String], stdin: &mut dyn Read) -> PluginOutput {
        run(args, stdin)
    }
}

#[derive(Serialize)]
struct JsonEmitOutput {
    target: &'static str,
    code: String,
}

fn refuse(refusal: &Refusal, code: u8) -> PluginOutput {
    let mut line = refusal.to_json_line();
    line.push('\n');
    PluginOutput::err(i32::from(code), line.into_bytes())
}

fn emit_error_code(error: &EmitError) -> u8 {
    match error {
        EmitError::Document(_) => EXIT_DATA_ERROR,
        EmitError::Codegen(_) => EXIT_TARGET_REFUSAL,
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

fn finish_text(output: Option<&str>, text: String) -> PluginOutput {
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

fn finish_artifact(output: Option<&str>, bytes: Vec<u8>) -> PluginOutput {
    match output {
        Some(path) if path != "-" => {
            if let Err(err) = fs::write(path, &bytes) {
                return refuse(
                    &Refusal::io(format!("failed to write artifact: {err}")),
                    EXIT_IO_ERROR,
                );
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Err(err) = fs::set_permissions(path, fs::Permissions::from_mode(0o755)) {
                    return refuse(
                        &Refusal::io(format!("failed to chmod artifact: {err}")),
                        EXIT_IO_ERROR,
                    );
                }
            }
            PluginOutput::ok(Vec::new())
        }
        _ => PluginOutput::ok(bytes),
    }
}

fn run_emit(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let mut input: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut as_json = false;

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
            "--json" => as_json = true,
            arg if arg.starts_with('-') && arg != "-" => {
                return refuse(
                    &Refusal::usage(format!("unexpected option `{arg}`")),
                    EXIT_USAGE,
                );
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
    let code = if input_path != "-" && Path::new(input_path).is_dir() {
        match emit_c_package_dir(Path::new(input_path)) {
            Ok(out) => out.render_combined(),
            Err(err) => {
                let (refusal, _) = Refusal::from_emit_error(&err);
                return refuse(&refusal, emit_error_code(&err));
            }
        }
    } else {
        let document = match read_input(input_path, stdin) {
            Ok(text) => text,
            Err(err) => {
                return refuse(
                    &Refusal::io(format!("failed to read `{input_path}`: {err}")),
                    EXIT_IO_ERROR,
                );
            }
        };
        match emit_c_document(&document) {
            Ok(out) => out.code,
            Err(err) => {
                let (refusal, _) = Refusal::from_emit_error(&err);
                return refuse(&refusal, emit_error_code(&err));
            }
        }
    };

    let rendered = if as_json {
        let payload = JsonEmitOutput { target: "c", code };
        match serde_json::to_string_pretty(&payload) {
            Ok(text) => format!("{text}\n"),
            Err(err) => {
                return refuse(
                    &Refusal::io(format!("failed to serialize output: {err}")),
                    EXIT_IO_ERROR,
                );
            }
        }
    } else {
        code
    };

    finish_text(output, rendered)
}

fn refuse_build_error(err: &BuildError) -> PluginOutput {
    match err {
        BuildError::Emit(emit_err) => {
            let (refusal, _) = Refusal::from_emit_error(emit_err);
            refuse(&refusal, emit_error_code(emit_err))
        }
        BuildError::ToolchainUnavailable(msg) => refuse(
            &Refusal::build("c_compiler_unavailable", "toolchain", msg),
            EXIT_UNAVAILABLE,
        ),
        BuildError::CompileFailed(msg) => refuse(
            &Refusal::build("c_compile_failed", "compile", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::LinkFailed(msg) => refuse(
            &Refusal::build("c_link_failed", "link", msg),
            EXIT_BUILD_ERROR,
        ),
        BuildError::Io(msg) => refuse(
            &Refusal::build("c_build_io_error", "io", msg),
            EXIT_IO_ERROR,
        ),
    }
}

fn run_build(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let mut input: Option<&str> = None;
    let mut output: Option<&str> = None;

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
            arg if arg.starts_with('-') && arg != "-" => {
                return refuse(
                    &Refusal::usage(format!("unexpected option `{arg}`")),
                    EXIT_USAGE,
                );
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
    let built = if input_path != "-" && Path::new(input_path).is_dir() {
        match build_c_package_dir(Path::new(input_path)) {
            Ok(artifact) => artifact,
            Err(err) => return refuse_build_error(&err),
        }
    } else {
        let document = match read_input(input_path, stdin) {
            Ok(text) => text,
            Err(err) => {
                return refuse(
                    &Refusal::io(format!("failed to read `{input_path}`: {err}")),
                    EXIT_IO_ERROR,
                );
            }
        };
        match build_c_document(&document) {
            Ok(artifact) => artifact,
            Err(err) => return refuse_build_error(&err),
        }
    };

    finish_artifact(output, built.bytes)
}

fn run(args: &[String], stdin: &mut dyn Read) -> PluginOutput {
    let Some(cmd) = args.first().map(String::as_str) else {
        return refuse(
            &Refusal::usage(
                "usage: faber-emit-c <capabilities | emit [path|dir|-] [-o path] [--json] | build [path|dir|-] [-o path]>",
            ),
            EXIT_USAGE,
        );
    };

    match cmd {
        "capabilities" | "--capabilities" if args.len() == 1 => {
            let mut json = capabilities_json();
            json.push('\n');
            PluginOutput::ok(json.into_bytes())
        }
        "emit" => run_emit(&args[1..], stdin),
        "build" => run_build(&args[1..], stdin),
        other => refuse(
            &Refusal::usage(format!(
                "unknown subcommand `{other}`; expected `capabilities`, `emit`, or `build`"
            )),
            EXIT_USAGE,
        ),
    }
}
