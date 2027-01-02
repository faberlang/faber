//! Opt-in CLI driver for native-frontend roundtrip corpus verification.

#[path = "native_roundtrip/mod.rs"]
mod adapters;

use adapters::coverage::{CoverageArgs, run_coverage_cmd};
use adapters::judge::{JudgeArgs, run_judge};
use adapters::requests::{RequestsArgs, run_requests};
use adapters::self_check::{SelfCheckArgs, run_self_check};
use clap::{Parser, Subcommand};
use faber_corpus::native_roundtrip::compare::{DEFAULT_MAX_DIFF_BYTES, DEFAULT_MAX_DIFF_LINES};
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
    /// Export a clean oracle-free B1 worker workspace (and optional Rust reference control).
    Requests {
        /// Persisted Phase A baseline snapshot directory.
        #[arg(long)]
        baseline: PathBuf,
        /// Fresh destination directory for the clean worker workspace (`inputs/`, `context/`, `output/`, `requests.jsonl`).
        #[arg(long)]
        out: PathBuf,
        /// Optional explicit suite root directory containing `corpus.toml`.
        #[arg(long)]
        suite_root: Option<PathBuf>,
        /// Optional library-home override (defaults to `<repo_root>/native`).
        #[arg(long)]
        library_home: Option<PathBuf>,
        /// Optional separate directory where independent Rust reference control `responses.jsonl` is exported.
        #[arg(long)]
        control_out: Option<PathBuf>,
        /// Optional provider name override for `--control-out`.
        #[arg(long)]
        provider_name: Option<String>,
        /// Optional provider version override for `--control-out`.
        #[arg(long)]
        provider_version: Option<String>,
        /// Optional provider revision override for `--control-out`.
        #[arg(long)]
        provider_revision: Option<String>,
    },
    /// Validate B1 candidate responses and judge raw outputs against the frozen A3 formatter and A6 baseline.
    Judge {
        /// Persisted Phase A baseline snapshot directory.
        #[arg(long)]
        baseline: PathBuf,
        /// Directory containing `responses.jsonl`, or direct path to `responses.jsonl`.
        #[arg(long)]
        responses: PathBuf,
        /// Output directory where `judge_summary.json`, `rows.jsonl`, and `diffs/` are written.
        #[arg(long)]
        out: PathBuf,
        /// Optional explicit path to `requests.jsonl` used to validate the response stream.
        #[arg(long)]
        requests: Option<PathBuf>,
        /// Optional explicit corpus `cases_dir` root.
        #[arg(long)]
        cases_root: Option<PathBuf>,
        /// Optional library-home override (defaults to `<repo_root>/native`).
        #[arg(long)]
        library_home: Option<PathBuf>,
        /// Optional repository root for formatter provenance (`bootstrap.toml`, `locale/`).
        #[arg(long)]
        repo_root: Option<PathBuf>,
        /// Maximum UTF-8 bytes kept in each bounded diff preview.
        #[arg(long, default_value_t = DEFAULT_MAX_DIFF_BYTES)]
        diff_max_bytes: usize,
        /// Maximum lines kept in each bounded diff preview.
        #[arg(long, default_value_t = DEFAULT_MAX_DIFF_LINES)]
        diff_max_lines: usize,
    },
    /// Run all 10 named B3 controls, baseline-fault checks, and the HIR mutation probe through live B1 and B2.
    SelfCheck {
        /// Persisted Phase A baseline snapshot directory.
        #[arg(long)]
        baseline: PathBuf,
        /// Output directory where `self_check_report.json`, `hir_mutation_probe.json`, and `suite/` are written.
        #[arg(long)]
        out: PathBuf,
        /// Optional explicit corpus `cases_dir` root.
        #[arg(long)]
        cases_root: Option<PathBuf>,
        /// Optional library-home override (defaults to `<repo_root>/native`).
        #[arg(long)]
        library_home: Option<PathBuf>,
        /// Optional repository root for the HIR mutation probe fixture and formatter provenance.
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
    /// Map observed Rust coverage, deterministic smoke selections, and source inventory index (B4).
    Coverage {
        /// Persisted Phase A baseline snapshot directory.
        #[arg(long)]
        baseline: PathBuf,
        /// Output directory where `coverage.jsonl`, `coverage_summary.json`, `smoke_selection.json`, and `source_inventory_index.json` are written.
        #[arg(long)]
        out: PathBuf,
        /// Optional repository root used to locate pinned inputs and inventory documents.
        #[arg(long)]
        observe_source_root: Option<PathBuf>,
        /// Optional library-home override used while tracing pinned inputs.
        #[arg(long)]
        library_home: Option<PathBuf>,
        /// Require all six `#5264`–`#5269` source inventory docs to exist on disk.
        #[arg(long)]
        require_inventory_docs: bool,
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
        } => run_verify_command(
            &baseline,
            library_home,
            expected_manifest.as_deref(),
            offline,
        ),
        Command::Compare { a, b } => compare_snapshots(&a, &b).map(|()| {
            println!("compare: OK {} == {}", a.display(), b.display());
        }),
        Command::Requests {
            baseline,
            out,
            suite_root,
            library_home,
            control_out,
            provider_name,
            provider_version,
            provider_revision,
        } => run_requests(&RequestsArgs {
            baseline,
            out,
            suite_root,
            library_home,
            control_out,
            provider_name,
            provider_version,
            provider_revision,
        })
        .map(|report| {
            let batch_short = report
                .batch_digest
                .get(..8)
                .unwrap_or(&report.batch_digest);
            let ctrl = report
                .control_responses_path
                .as_ref()
                .map_or_else(|| "none".to_owned(), |path| path.display().to_string());
            println!(
                "requests: {} ({} case(s), batch={batch_short}, control={ctrl})",
                report.workspace_dir.display(),
                report.case_count
            );
        }),
        Command::Judge {
            baseline,
            responses,
            out,
            requests,
            cases_root,
            library_home,
            repo_root,
            diff_max_bytes,
            diff_max_lines,
        } => run_judge(&JudgeArgs {
            baseline,
            responses,
            out,
            requests,
            cases_root,
            library_home,
            repo_root,
            diff_max_bytes,
            diff_max_lines,
        })
        .map(|report| {
            let (matched, expected) = report
                .compare
                .as_ref()
                .map_or((0, 0), |cmp| (cmp.matched_count, cmp.expected_case_count));
            println!(
                "judge: {} ({matched}/{expected} matched)",
                report.status.as_str()
            );
        }),
        Command::SelfCheck {
            baseline,
            out,
            cases_root,
            library_home,
            repo_root,
        } => run_self_check(&SelfCheckArgs {
            baseline,
            out,
            cases_root,
            library_home,
            repo_root,
        })
        .map(|report| {
            let probe_ok = report.hir_probe.as_ref().is_some_and(|p| p.passed);
            println!(
                "self-check: OK ({} controls, {} baseline fault checks, hir_probe={probe_ok})",
                report.controls.len(),
                report.baseline_fault_checks.len()
            );
        }),
        Command::Coverage {
            baseline,
            out,
            observe_source_root,
            library_home,
            require_inventory_docs,
        } => run_coverage_cmd(&CoverageArgs {
            baseline,
            out,
            observe_source_root,
            library_home,
            require_inventory_docs,
        })
        .map(|summary| {
            println!(
                "coverage: {} ({}/{} reconciled, {} families, {} blockers)",
                summary.status.as_str(),
                summary.reconciled_once_count,
                summary.expected_denominator,
                summary.family_count,
                summary.blockers.len()
            );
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

fn run_verify_command(
    baseline: &std::path::Path,
    library_home: Option<PathBuf>,
    expected_manifest: Option<&std::path::Path>,
    offline: bool,
) -> Result<(), String> {
    let expected_manifest_sha256 = expected_manifest
        .map(|path| {
            fs::read(path)
                .map(|bytes| handroll::sha256_hex(&bytes))
                .map_err(|error| {
                    format!("cannot read expected manifest {}: {error}", path.display())
                })
        })
        .transpose()?;
    let report = verify_snapshot(
        baseline,
        &VerifyOptions {
            offline,
            library_home,
            expected_manifest_sha256,
            ..VerifyOptions::default()
        },
    )?;
    let mode = if report.offline { "offline" } else { "online" };
    println!(
        "verify: OK {} ({} case(s), {} blob(s), eligibility={}, mode={mode})",
        report.baseline_dir.display(),
        report.case_count,
        report.blob_count,
        report.metadata.eligibility.as_str(),
    );
    Ok(())
}
