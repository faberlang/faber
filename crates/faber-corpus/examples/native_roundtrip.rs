//! Opt-in CLI driver for native-frontend roundtrip corpus verification.

use clap::{Parser, Subcommand};
use faber_corpus::native_roundtrip::inventory::{run_inventory, write_inventory_outputs};
use faber_corpus::native_roundtrip::normalize::{run_normalize, write_normalize_outputs};
use faber_corpus::native_roundtrip::reference::{run_reference, write_reference_outputs};
use faber_corpus::native_roundtrip::shard::{BaselineShardOptions, run_baseline_shard};
use faber_corpus::native_roundtrip::snapshot::{
    BaselineOptions, VerifyOptions, capture_baseline, compare_snapshots, verify_snapshot,
};
use std::fs;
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
    /// Persist a reproducible, atomically staged baseline snapshot for a corpus suite.
    Baseline {
        /// Path to the corpus suite directory (must contain `corpus.toml`).
        #[arg(long)]
        suite: PathBuf,
        /// Destination snapshot directory (must not already exist).
        #[arg(long)]
        out: PathBuf,
        /// Optional exact repo-relative path to capture a single case.
        #[arg(long)]
        case: Option<PathBuf>,
        /// Optional library-home override (defaults to `<repo_root>/native`).
        #[arg(long)]
        library_home: Option<PathBuf>,
        /// Number of parallel worker processes (`1` runs in-process sequentially).
        #[arg(long, default_value_t = 1)]
        jobs: usize,
    },
    /// Internal worker subcommand for parallel `baseline --jobs` sharding.
    #[command(hide = true)]
    BaselineShard {
        /// Path to the corpus suite directory (must contain `corpus.toml`).
        #[arg(long)]
        suite: PathBuf,
        /// Path to the precomputed `manifest.jsonl`.
        #[arg(long)]
        manifest: PathBuf,
        /// Output directory for this shard's results and blobs.
        #[arg(long)]
        out: PathBuf,
        /// Zero-based shard index.
        #[arg(long)]
        shard_index: usize,
        /// Total shard count.
        #[arg(long)]
        shard_count: usize,
        /// Optional library-home override.
        #[arg(long)]
        library_home: Option<PathBuf>,
    },
    /// Verify snapshot artifact integrity, row invariants, and live environment consistency.
    Verify {
        /// Path to the persisted baseline snapshot directory.
        #[arg(long)]
        baseline: PathBuf,
        /// Optional library-home override for live `library_content_sha256` verification.
        #[arg(long)]
        library_home: Option<PathBuf>,
        /// Optional pinned source `manifest.jsonl` file hashed and checked against snapshot.
        #[arg(long)]
        expected_manifest: Option<PathBuf>,
        /// Check internal integrity and self-consistency only (skip live environment checks).
        #[arg(long)]
        offline: bool,
    },
    /// Verify two snapshots offline and assert byte-for-byte replay equality.
    Compare {
        /// First snapshot directory.
        #[arg(long)]
        a: PathBuf,
        /// Second snapshot directory.
        #[arg(long)]
        b: PathBuf,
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
        Command::Baseline {
            suite,
            out,
            case,
            library_home,
            jobs,
        } => capture_baseline(&BaselineOptions {
            suite,
            out_dir: out,
            case_filter: case,
            library_home,
            jobs,
        })
        .map(|report| {
            let manifest_short = report
                .metadata
                .manifest_sha256
                .get(..8)
                .unwrap_or(&report.metadata.manifest_sha256);
            let results_short = report
                .metadata
                .results_sha256
                .get(..8)
                .unwrap_or(&report.metadata.results_sha256);
            println!(
                "baseline: {} ({} case(s), eligibility={}, manifest={manifest_short}, results={results_short})",
                report.out_dir.display(),
                report.case_count,
                report.metadata.eligibility.as_str(),
            );
        }),
        Command::BaselineShard {
            suite,
            manifest,
            out,
            shard_index,
            shard_count,
            library_home,
        } => run_baseline_shard(&BaselineShardOptions {
            suite,
            manifest,
            out_dir: out,
            shard_index,
            shard_count,
            library_home,
        })
        .map(|count| {
            println!("baseline-shard: {shard_index}/{shard_count} ({count} case(s))");
        }),
        Command::Verify {
            baseline,
            library_home,
            expected_manifest,
            offline,
        } => expected_manifest
            .as_deref()
            .map(|path| {
                fs::read(path)
                    .map(|bytes| handroll::sha256_hex(&bytes))
                    .map_err(|error| {
                        format!(
                            "cannot read expected manifest {}: {error}",
                            path.display()
                        )
                    })
            })
            .transpose()
            .and_then(|expected_manifest_sha256| {
                verify_snapshot(
                    &baseline,
                    &VerifyOptions {
                        offline,
                        library_home,
                        expected_manifest_sha256,
                        ..VerifyOptions::default()
                    },
                )
            })
            .map(|report| {
            let mode = if report.offline { "offline" } else { "online" };
            println!(
                "verify: OK {} ({} case(s), {} blob(s), eligibility={}, mode={mode})",
                report.baseline_dir.display(),
                report.case_count,
                report.blob_count,
                report.metadata.eligibility.as_str(),
            );
        }),
        Command::Compare { a, b } => compare_snapshots(&a, &b).map(|()| {
            println!("compare: OK {} == {}", a.display(), b.display());
        }),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
