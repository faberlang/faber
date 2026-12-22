//! CLI entrypoint for the standalone `faber-emit-swift` HIR emitter plugin.

use faber_emit_swift::build::{
    BuildError, BuildKind, build_swift_document, build_swift_package_dir,
};
use faber_emit_swift::document::emit_swift_document_with_options;
use faber_emit_swift::loaded_adapter::EmitOptions;
use faber_emit_swift::package::emit_swift_package_dir_with_options;
use faber_emit_swift::protocol::{
    EXIT_BUILD_ERROR, EXIT_IO_ERROR, EXIT_UNAVAILABLE, EXIT_USAGE, Refusal, capabilities_json,
    write_refusal,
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
    let mut library = false;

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
            "--library" => library = true,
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

    let options = EmitOptions { library };
    let input_path = input.unwrap_or("-");
    let emitted = if input_path != "-" && Path::new(input_path).is_dir() {
        match emit_swift_package_dir_with_options(Path::new(input_path), &options) {
            Ok(out) => out,
            Err(err) => {
                let (refusal, code) = Refusal::from_emit_error(&err);
                write_refusal(&refusal);
                return code;
            }
        }
    } else {
        let document = match read_input(input_path) {
            Ok(text) => text,
            Err(err) => {
                write_refusal(&Refusal::io(format!(
                    "failed to read `{input_path}`: {err}"
                )));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        };

        match emit_swift_document_with_options(&document, &options) {
            Ok(out) => out,
            Err(err) => {
                let (refusal, code) = Refusal::from_emit_error(&err);
                write_refusal(&refusal);
                return code;
            }
        }
    };

    let rendered = if as_json {
        let payload = JsonEmitOutput {
            target: "swift",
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

fn write_artifact(output: Option<&str>, bytes: &[u8], kind: BuildKind) -> io::Result<()> {
    match output {
        Some(path) if path != "-" => {
            fs::write(path, bytes)?;
            #[cfg(unix)]
            if kind == BuildKind::Binary {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
            }
            Ok(())
        }
        _ => io::stdout().write_all(bytes),
    }
}

fn refuse_build_error(err: &BuildError) -> ExitCode {
    match err {
        BuildError::Emit(emit_err) => {
            let (refusal, code) = Refusal::from_emit_error(emit_err);
            write_refusal(&refusal);
            code
        }
        BuildError::RuntimeNotFound(msg) => {
            write_refusal(&Refusal::build("swift_runtime_not_found", "runtime", msg));
            ExitCode::from(EXIT_UNAVAILABLE)
        }
        BuildError::ToolchainUnavailable(msg) => {
            write_refusal(&Refusal::build(
                "swift_toolchain_unavailable",
                "toolchain",
                msg,
            ));
            ExitCode::from(EXIT_UNAVAILABLE)
        }
        BuildError::CompileFailed(msg) => {
            write_refusal(&Refusal::build("swift_compile_failed", "compile", msg));
            ExitCode::from(EXIT_BUILD_ERROR)
        }
        BuildError::Io(msg) => {
            write_refusal(&Refusal::build("swift_build_io_error", "io", msg));
            ExitCode::from(EXIT_IO_ERROR)
        }
    }
}

fn run_build(args: &[String]) -> ExitCode {
    let mut input: Option<&str> = None;
    let mut output: Option<&str> = None;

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
    let built = if input_path != "-" && Path::new(input_path).is_dir() {
        match build_swift_package_dir(Path::new(input_path)) {
            Ok(artifact) => artifact,
            Err(err) => return refuse_build_error(&err),
        }
    } else {
        let document = match read_input(input_path) {
            Ok(text) => text,
            Err(err) => {
                write_refusal(&Refusal::io(format!(
                    "failed to read `{input_path}`: {err}"
                )));
                return ExitCode::from(EXIT_IO_ERROR);
            }
        };

        match build_swift_document(&document) {
            Ok(artifact) => artifact,
            Err(err) => return refuse_build_error(&err),
        }
    };

    match write_artifact(output, &built.bytes, built.kind) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            write_refusal(&Refusal::io(format!("failed to write artifact: {err}")));
            ExitCode::from(EXIT_IO_ERROR)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        write_refusal(&Refusal::usage(
            "usage: faber-emit-swift <capabilities | emit [path|dir|-] [-o path] [--json] [--library] | build [path|dir|-] [-o path]>",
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
