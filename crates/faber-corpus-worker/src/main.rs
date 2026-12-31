//! Binary entrypoint for `faber-corpus-worker`.

use clap::Parser;
use faber_corpus_worker::cli::{Cli, run_cli};
use std::process::ExitCode;

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run_cli(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("faber-corpus-worker: {err}");
            ExitCode::FAILURE
        }
    }
}
