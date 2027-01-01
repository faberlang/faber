//! Opt-in CLI driver for native-frontend roundtrip corpus verification.

use clap::{Parser, Subcommand};
use faber_corpus::native_roundtrip::inventory::{run_inventory, write_inventory_outputs};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "native_roundtrip")]
#[command(about = "Deterministic native-frontend roundtrip harness")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inventory every `.fab` file in a corpus suite deterministically.
    Inventory {
        /// Path to the corpus suite directory (must contain `corpus.toml`).
        #[arg(long)]
        suite: PathBuf,
        /// Output directory where `inventory.jsonl` and `reconciliation.json` are written.
        #[arg(long)]
        out: PathBuf,
        /// Optional exact repo-relative path to inventory a single case.
        #[arg(long)]
        case: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Inventory { suite, out, case } => run_inventory(&suite, case.as_deref())
            .and_then(|output| write_inventory_outputs(&out, &output)),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
