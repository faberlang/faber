//! Thin CLI entrypoint for the `radix-lir-oracle` differential provider binary.

use radix_lir_oracle::provider::{
    CliAction, CliOutput, EXIT_ERROR, error_output, execute_text, parse_args, version_output,
};
use std::io::{self, Write};
use std::process::ExitCode;

fn write_all(mut stream: impl Write, text: &str) -> bool {
    stream.write_all(text.as_bytes()).is_ok()
}

fn emit(output: &CliOutput) -> ExitCode {
    if !output.stdout.is_empty() && !write_all(io::stdout().lock(), &output.stdout) {
        return ExitCode::from(EXIT_ERROR);
    }
    if !output.stderr.is_empty() && !write_all(io::stderr().lock(), &output.stderr) {
        return ExitCode::from(EXIT_ERROR);
    }
    ExitCode::from(output.exit_code)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let output = match parse_args(&args) {
        Ok(CliAction::Version) => version_output(),
        Ok(CliAction::Invoke {
            lir_path,
            export,
            args,
        }) => match std::fs::read_to_string(&lir_path) {
            Ok(source) => execute_text(&source, &export, &args),
            Err(err) => error_output(format!("failed to read `{lir_path}`: {err}")),
        },
        Err(msg) => error_output(msg),
    };
    emit(&output)
}
