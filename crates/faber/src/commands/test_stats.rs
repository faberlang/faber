//! Diagnostic-statistics schema and sink for one `faber test` invocation.
//!
//! `test` supplies a proba report, per-case wall milliseconds keyed by its result-key function,
//! package identity, whole-run wall milliseconds, and the intended exit status. Proba and the
//! MIR runner own execution and measurement; this module copies their observations and reuses
//! `run_stats` meter rows. No HIR/MIR arenas or linker identities are needed after reporting.
//!
//! Construction sorts cases by rendered path and host rows by module/name or intrinsic name.
//! Sorting stabilizes row order, not timestamps or measured durations. Missing case durations
//! become zero; missing meter snapshots become empty arrays, not proof of no work. Outcome counts
//! come from the report, not the supplied exit code. Serde rejects unknown fields but does not
//! validate labels, path uniqueness, ordering, or count consistency on deserialization.
//!
//! Artifacts are diagnostic-only. Construction reads the timestamp clock but does not execute
//! cases. Emission serializes before writing the optional unframed file, then optional framed
//! stdout, through `run_stats::emit_framed`. Failures return I/O errors without rollback; `test`
//! owns diagnostics and process exit, including failure to create the statistics output.

use super::run_stats::{
    self, FaberMetadata, FunctionMetadata, IntrinsicMetadata, MeterMetadata, PackageMetadata,
};
use proba::{CaseOutcome, CaseResult, ProbaReport};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io;
use std::path::PathBuf;

/// Stdout separator before a compact test artifact; the JSON file never includes this line.
pub(crate) const STATS_MARKER: &str = "--- faber-test-stats ---";

/// Owned version-1 artifact for an executed test report, including unsuccessful cases.
///
/// The constructor supplies current schema labels and stable row ordering. Deserialization and
/// direct field construction do not enforce those conventions. This is distinct from the normal
/// JSON test report: it carries meter observations rather than the blocked-case census. Captured
/// stdout/stderr are not serialized here. Timing fields use milliseconds for run/case wall time
/// and nanoseconds for shared meter durations; those intervals can overlap and are not additive.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct TestStatsArtifact {
    /// Discriminator set to `faber-test-stats` by `new`.
    pub(crate) kind: String,
    /// Schema version shared with run statistics; constructors currently write 1.
    pub(crate) format_version: u32,
    /// UTC creation timestamp, or `unknown-time` for a clock before the Unix epoch.
    pub(crate) generated_at: String,
    /// Binary Cargo package version; constructors leave the optional commit unset.
    pub(crate) faber: FaberMetadata,
    /// Package identity supplied by the command, including its fallback labels when needed.
    pub(crate) package: PackageMetadata,
    /// Historical runner label `scena`; not a product-output choice or a claim of GPU execution.
    pub(crate) route: String,
    /// Whole-run wall duration, intended exit code, and report-derived outcome counts.
    /// Fail-fast counts only rows produced before stopping; unvisited cases have no rows.
    pub(crate) run: TestRunMetadata,
    /// Interpretation of the shared host function/intrinsic observations.
    pub(crate) meter: MeterMetadata,
    /// Case rows sorted by rendered path; empty when the caller reports no selected cases.
    pub(crate) cases: Vec<TestCaseStats>,
}

/// Caller-defined wall window and process status with outcome counts from the report.
///
/// The CLI starts its window after configuration and samples it after report printing and package
/// metadata lookup, before artifact construction or sink writes. Per-unit linking and case setup
/// are included. Zero cases can still produce a zero exit status when the caller allows an empty
/// run; this does not change the underlying empty report's unsuccessful `success()` predicate.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct TestRunMetadata {
    /// Caller-measured whole-run elapsed wall milliseconds, not a sum of case times.
    pub(crate) wall_ms: u64,
    /// Intended command exit status, independent of the counts below. A later sink failure can
    /// replace this status, so it is not a record of the final observed process exit.
    pub(crate) exit: i32,
    /// Number of report results with a passed outcome.
    pub(crate) passed: usize,
    /// Number of report results with a failed outcome.
    pub(crate) failed: usize,
    /// Number of report results that could not execute, distinct from ordinary failures.
    pub(crate) blocked: usize,
    /// Number of source/runtime-skipped results present in the report, not filtered-out cases.
    pub(crate) skipped: usize,
}

/// One selected case's outcome, caller-measured duration, and optional meter observations.
///
/// Function and intrinsic rows may be empty for a skipped/blocked case or a case with no snapshot;
/// the schema does not distinguish an absent collector from an empty one. Paths are display keys,
/// not validated unique identities, and timings need not add up to whole-run wall time. Repeated
/// cases carry only their last attempted execution's meter snapshot, while `duration_ms` can
/// include every attempted repetition. This module does not merge observations across attempts.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct TestCaseStats {
    /// Displayed unit path, `::`, then `suite/name` (or just `name` for a root case).
    pub(crate) path: String,
    /// Source-level case title, without the suite prefix.
    pub(crate) name: String,
    /// Suite path joined by `/`; empty for a case outside any suite.
    pub(crate) suite: String,
    /// Outcome spelling: `passed`, `failed`, `blocked`, or `skipped`.
    pub(crate) status: String,
    /// Caller-measured case-batch wall milliseconds, including setup and repetitions; zero if
    /// no duration key was found. Zero is also a valid sub-millisecond measurement.
    pub(crate) duration_ms: u128,
    /// `None` for passed cases; failure message, blocking explanation, or skip reason otherwise.
    /// Absence is serialized as JSON null rather than omitting the field.
    pub(crate) reason: Option<String>,
    /// Module/name-sorted aggregates copied from the case snapshot; empty when unavailable.
    pub(crate) functions: Vec<FunctionMetadata>,
    /// Name-sorted intrinsic aggregates copied from the case snapshot; empty when unavailable.
    pub(crate) intrinsics: Vec<IntrinsicMetadata>,
}

impl TestStatsArtifact {
    /// Snapshot the report and look up its durations without changing case outcomes.
    ///
    /// `result_key` must use the same keys as `durations_ms`; absent entries become zero. The
    /// callback affects only duration lookup: serialized paths are built independently from each
    /// result. Counts come from `report`; wall time, package identity, and exit are trusted as
    /// supplied. Cases sort by path, preserving original order among equal paths.
    ///
    /// This reads the system clock for metadata and copies snapshots; it does not execute tests.
    /// An empty report is accepted. Duration keys need not be unique: matching case rows then
    /// receive the same stored duration, and unused map entries do not appear in the artifact.
    ///
    /// # Panics
    ///
    /// A panic from the caller-supplied `result_key` callback propagates unchanged.
    pub(crate) fn new(
        package: PackageMetadata,
        report: &ProbaReport,
        durations_ms: &HashMap<String, u128>,
        wall_ms: u64,
        exit: i32,
        result_key: impl Fn(&CaseResult) -> String,
    ) -> Self {
        let mut cases = report
            .results
            .iter()
            .map(|result| {
                let key = result_key(result);
                TestCaseStats::from_result(result, durations_ms.get(&key).copied().unwrap_or(0))
            })
            .collect::<Vec<_>>();
        // Sort copies rather than the execution report: ordinary reports retain execution order,
        // while consumers of this artifact need stable lookup order even after failures.
        cases.sort_by(|left, right| left.path.cmp(&right.path));
        Self {
            kind: "faber-test-stats".to_owned(),
            format_version: run_stats::FORMAT_VERSION,
            generated_at: run_stats::generated_at(),
            faber: FaberMetadata {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                commit: None,
            },
            package,
            route: run_stats::ROUTE.to_owned(),
            run: TestRunMetadata {
                wall_ms,
                exit,
                passed: report.passed(),
                failed: report.failed(),
                blocked: report.blocked(),
                skipped: report.skipped(),
            },
            meter: MeterMetadata {
                clock: run_stats::CLOCK.to_owned(),
                durations: run_stats::DurationMetadata {
                    method: run_stats::DURATION_METHOD.to_owned(),
                    size: run_stats::DURATION_SIZE,
                    exact: false,
                },
                self_time: run_stats::SELF_TIME.to_owned(),
                note: run_stats::NOTE.to_owned(),
            },
            cases,
        }
    }
}

impl TestCaseStats {
    /// Copy outcome text and meter rows, representing an absent snapshot with empty arrays.
    ///
    /// The supplied duration is retained even for a skipped or blocked case. Sorting removes
    /// collector iteration order without merging rows that happen to share a name.
    fn from_result(result: &CaseResult, duration_ms: u128) -> Self {
        let (status, reason) = match &result.outcome {
            CaseOutcome::Passed => ("passed", None),
            CaseOutcome::Failed { message } => ("failed", Some(message.clone())),
            CaseOutcome::Blocked { reason } => ("blocked", Some(reason.clone())),
            CaseOutcome::Skipped { reason } => ("skipped", Some(reason.clone())),
        };
        let stats = result.stats.clone().unwrap_or_default();
        let mut functions = stats
            .functions
            .into_iter()
            .map(FunctionMetadata::from)
            .collect::<Vec<_>>();
        functions.sort_by(|left, right| {
            left.module
                .cmp(&right.module)
                .then_with(|| left.name.cmp(&right.name))
        });
        let mut intrinsics = stats
            .intrinsics
            .into_iter()
            .map(IntrinsicMetadata::from)
            .collect::<Vec<_>>();
        intrinsics.sort_by(|left, right| left.name.cmp(&right.name));
        Self {
            path: format!("{}::{}", result.unit_path.display(), result.display_path()),
            name: result.name.clone(),
            suite: result.suite_path.clone(),
            status: status.to_owned(),
            duration_ms,
            reason,
            functions,
            intrinsics,
        }
    }
}

/// Serialize a compact test artifact and send it to the requested sinks.
///
/// `None` disables the file sink; `stdout=false` disables marker-framed stdout. Serialization
/// still occurs if both are disabled. The file is created/truncated first without a newline;
/// stdout then receives the marker and JSON on separate newline-terminated lines and is flushed.
/// The same encoded bytes feed both sinks, so a dual-sink call cannot acquire a second timestamp
/// or different row order. These are ordinary writes, not atomic file replacement.
///
/// # Errors
///
/// Returns `InvalidData` with the original `serde_json::Error` for serialization failure, or the
/// first sink I/O error. Parent directories are not created and earlier writes are not rolled
/// back. The command translates these causes into process exit statuses via `run_stats`.
pub(crate) fn emit(
    artifact: &TestStatsArtifact,
    stdout: bool,
    stats_file: Option<&PathBuf>,
) -> io::Result<()> {
    let json = serde_json::to_string(artifact)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    run_stats::emit_framed(STATS_MARKER, &json, stdout, stats_file)
}
