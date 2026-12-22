use faber_emit_isa::build_executable_bytes_for_target;
use faber_emit_isa::document::{TargetArch, compile_for_target};
use faber_emit_isa::protocol::{Refusal, capabilities_json};
use isa_aarch64::OptLevel;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("capabilities") => {
            println!("{}", capabilities_json());
            ExitCode::SUCCESS
        }
        Some("emit") => run_emit(&args[1..]),
        Some("build") => run_build(&args[1..]),
        Some(other) => {
            let (refusal, code) = Refusal::usage(format!("unknown subcommand `{other}`"));
            refusal.emit_stderr();
            code
        }
        None => {
            let (refusal, code) =
                Refusal::usage("expected subcommand: `capabilities`, `emit`, or `build`");
            refusal.emit_stderr();
            code
        }
    }
}

fn run_emit(args: &[String]) -> ExitCode {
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
            "--arch" => {
                i += 1;
                if i >= args.len() {
                    let (r, c) = Refusal::usage("`--arch` requires a target triple");
                    r.emit_stderr();
                    return c;
                }
                match TargetArch::parse(&args[i]) {
                    Some(t) => arch = t,
                    None => {
                        let (r, c) = Refusal::usage(format!(
                            "unsupported `--arch` value `{}` (expected `aarch64-apple-darwin` or `x86_64-unknown-linux-gnu`)",
                            args[i]
                        ));
                        r.emit_stderr();
                        return c;
                    }
                }
            }
            arg if arg.starts_with("--arch=") => {
                let val = &arg["--arch=".len()..];
                match TargetArch::parse(val) {
                    Some(t) => arch = t,
                    None => {
                        let (r, c) = Refusal::usage(format!(
                            "unsupported `--arch` value `{val}` (expected `aarch64-apple-darwin` or `x86_64-unknown-linux-gnu`)"
                        ));
                        r.emit_stderr();
                        return c;
                    }
                }
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    let (r, c) = Refusal::usage("`-o` requires a path");
                    r.emit_stderr();
                    return c;
                }
                output_path = Some(PathBuf::from(&args[i]));
            }
            arg if !arg.starts_with('-') || arg == "-" => {
                input_path = Some(arg.to_owned());
            }
            other => {
                let (r, c) = Refusal::usage(format!("unknown flag `{other}`"));
                r.emit_stderr();
                return c;
            }
        }
        i += 1;
    }

    let input = match read_input(input_path.as_deref()) {
        Ok(s) => s,
        Err((r, c)) => {
            r.emit_stderr();
            return c;
        }
    };

    let (_program, compiled) = match compile_for_target(&input, arch, opt) {
        Ok(v) => v,
        Err(err) => {
            let (r, c) = Refusal::from_document_error(&err);
            r.emit_stderr();
            return c;
        }
    };

    let bytes = if asm_mode {
        let mut s = compiled.asm;
        s.push('\n');
        s.into_bytes()
    } else {
        compiled.obj_bytes
    };

    write_output(output_path.as_deref(), &bytes)
}

fn run_build(args: &[String]) -> ExitCode {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut opt = OptLevel::Basic;
    let mut arch = TargetArch::host_default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--opt=none" => opt = OptLevel::None,
            "--opt=basic" => opt = OptLevel::Basic,
            "--arch" => {
                i += 1;
                if i >= args.len() {
                    let (r, c) = Refusal::usage("`--arch` requires a target triple");
                    r.emit_stderr();
                    return c;
                }
                match TargetArch::parse(&args[i]) {
                    Some(t) => arch = t,
                    None => {
                        let (r, c) =
                            Refusal::usage(format!("unsupported `--arch` value `{}`", args[i]));
                        r.emit_stderr();
                        return c;
                    }
                }
            }
            arg if arg.starts_with("--arch=") => {
                let val = &arg["--arch=".len()..];
                match TargetArch::parse(val) {
                    Some(t) => arch = t,
                    None => {
                        let (r, c) = Refusal::usage(format!("unsupported `--arch` value `{val}`"));
                        r.emit_stderr();
                        return c;
                    }
                }
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    let (r, c) = Refusal::usage("`-o` requires a path");
                    r.emit_stderr();
                    return c;
                }
                output_path = Some(PathBuf::from(&args[i]));
            }
            arg if !arg.starts_with('-') || arg == "-" => {
                input_path = Some(arg.to_owned());
            }
            other => {
                let (r, c) = Refusal::usage(format!("unknown flag `{other}`"));
                r.emit_stderr();
                return c;
            }
        }
        i += 1;
    }

    let input = match read_input(input_path.as_deref()) {
        Ok(s) => s,
        Err((r, c)) => {
            r.emit_stderr();
            return c;
        }
    };

    let exe_bytes = match build_executable_bytes_for_target(&input, arch, opt) {
        Ok(b) => b,
        Err(msg) => {
            let (r, c) = Refusal::io(msg);
            r.emit_stderr();
            return c;
        }
    };

    write_output(output_path.as_deref(), &exe_bytes)
}

fn read_input(path: Option<&str>) -> Result<String, (Refusal, ExitCode)> {
    match path {
        None | Some("-") => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| Refusal::io(format!("read stdin: {e}")))?;
            Ok(buf)
        }
        Some(p) => fs::read_to_string(p).map_err(|e| Refusal::io(format!("read `{p}`: {e}"))),
    }
}

fn write_output(path: Option<&std::path::Path>, bytes: &[u8]) -> ExitCode {
    match path {
        Some(p) => {
            if let Err(e) = fs::write(p, bytes) {
                let (r, c) = Refusal::io(format!("write `{}`: {e}", p.display()));
                r.emit_stderr();
                return c;
            }
            ExitCode::SUCCESS
        }
        None => {
            if let Err(e) = io::stdout().write_all(bytes) {
                let (r, c) = Refusal::io(format!("write stdout: {e}"));
                r.emit_stderr();
                return c;
            }
            ExitCode::SUCCESS
        }
    }
}
