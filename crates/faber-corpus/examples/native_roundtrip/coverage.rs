//! Adapter wiring `native_roundtrip coverage --baseline DIR --out DIR` to B4 `coverage`.

use faber_corpus::native_roundtrip::coverage::{
    CoverageOptions, CoverageStatus, CoverageSummary, run_coverage_with_options,
    write_coverage_outputs,
};
use std::path::PathBuf;

/// Arguments for the `coverage` CLI subcommand.
#[derive(Debug, Clone)]
pub struct CoverageArgs {
    /// Persisted Phase A baseline snapshot directory.
    pub baseline: PathBuf,
    /// Output directory where `coverage.jsonl`, `coverage_summary.json`, `smoke_selection.json`,
    /// and `source_inventory_index.json` are written.
    pub out: PathBuf,
    /// Optional repository root used to locate pinned inputs and inventory documents.
    pub observe_source_root: Option<PathBuf>,
    /// Optional library-home override used while tracing pinned inputs.
    pub library_home: Option<PathBuf>,
    /// Require all six `#5264`–`#5269` source inventory docs to exist on disk.
    pub require_inventory_docs: bool,
}

/// Execute `coverage`: run B4 coverage mapping with strict defaults, persist all four artifacts
/// (`coverage.jsonl`, `coverage_summary.json`, `smoke_selection.json`,
/// `source_inventory_index.json`), and return `Err` when explicit blockers leave status `blocked`.
///
/// # Errors
///
/// Returns an error if offline snapshot verification fails, artifact writes fail, or coverage
/// status is `blocked` (after persisting the blocked artifacts so blockers remain inspectable).
pub fn run_coverage_cmd(args: &CoverageArgs) -> Result<CoverageSummary, String> {
    let mut options = CoverageOptions::for_baseline(args.baseline.clone());
    options
        .observe_source_root
        .clone_from(&args.observe_source_root);
    options.library_home.clone_from(&args.library_home);
    options.require_inventory_docs = args.require_inventory_docs;

    let output = run_coverage_with_options(&options)?;
    write_coverage_outputs(&args.out, &output)?;
    let summary = output.summary;

    if summary.status == CoverageStatus::Blocked {
        return Err(format!(
            "coverage blocked ({} blocker(s), reconciled {}/{}); see {}/coverage_summary.json",
            summary.blockers.len(),
            summary.reconciled_once_count,
            summary.expected_denominator,
            args.out.display()
        ));
    }

    Ok(summary)
}
