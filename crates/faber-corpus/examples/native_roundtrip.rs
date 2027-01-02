//! Opt-in CLI driver for native-frontend roundtrip corpus verification.

use clap::{Parser, Subcommand};
use faber_corpus::native_roundtrip::inventory::{run_inventory, write_inventory_outputs};
use faber_corpus::native_roundtrip::normalize::{run_normalize, write_normalize_outputs};
use faber_corpus::native_roundtrip::reference::{run_reference, write_reference_outputs};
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
    /// Capture genuine same-locale Rust HIR re-emission reference rows for a corpus suite.
    Reference {
        /// Path to the corpus suite directory (must contain `corpus.toml`).
        #[arg(long)]
        suite: PathBuf,
        /// Output directory where `reference.jsonl`, `reference_summary.json`, and `blobs/` are written.
        #[arg(long)]
        out: PathBuf,
        /// Optional exact repo-relative path to capture a single case.
        #[arg(long)]
        case: Option<PathBuf>,
        /// Optional library-home override (defaults to `<repo_root>/native`).
        #[arg(long)]
        library_home: Option<PathBuf>,
    },
    /// Emit program/test sections, reconstruct raw documents, and apply the frozen canonical formatter.
    Normalize {
        /// Path to the corpus suite directory (must contain `corpus.toml`).
        #[arg(long)]
        suite: PathBuf,
        /// Output directory where `normalize.jsonl`, `normalize_summary.json`, and `blobs/` are written.
        #[arg(long)]
        out: PathBuf,
        /// Optional exact repo-relative path to normalize a single case.
        #[arg(long)]
        case: Option<PathBuf>,
        /// Optional library-home override (defaults to `<repo_root>/native`).
        #[arg(long)]
        library_home: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Inventory { suite, out, case } => run_inventory(&suite, case.as_deref())
            .and_then(|output| write_inventory_outputs(&out, &output)),
        Command::Reference {
            suite,
            out,
            case,
            library_home,
        } => run_reference(&suite, case.as_deref(), library_home.as_deref())
            .and_then(|output| write_reference_outputs(&out, &output)),
        Command::Normalize {
            suite,
            out,
            case,
            library_home,
        } => run_normalize(&suite, case.as_deref(), library_home.as_deref())
            .and_then(|output| write_normalize_outputs(&out, &output)),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
