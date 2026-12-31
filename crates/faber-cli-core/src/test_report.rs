//! Shared result accounting and text/JSON reporting for `faber test`.
//!
//! Both the host-only command module (`commands::test`) and the device-runtime adapter
//! (`device_cli::test_cmd`) delegate duration metadata, case-result recording, gap classification
//! for rendered reports, and text/JSON output here. Callers supply timing observations and
//! device/session execution details.

use crate::exit_status;
use proba::{CaseOutcome, CaseResult, ProbaReport, format_summary};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Wall observations kept outside proba's execution report for both reporting formats and stats.
#[derive(Debug, Default)]
pub(crate) struct RunMetadata {
    /// Case-batch milliseconds keyed by `result_key`; missing entries render as zero. Listing and
    /// synthesized unit-block reports have no entries. Equal display keys overwrite earlier times.
    durations_ms: HashMap<String, u128>,
}

impl RunMetadata {
    /// Store elapsed wall milliseconds for `result`, replacing any earlier entry with the same key.
    pub(crate) fn record_duration(&mut self, result: &CaseResult, elapsed_ms: u128) {
        self.durations_ms.insert(result_key(result), elapsed_ms);
    }

    /// Look up elapsed wall milliseconds by `result_key`, defaulting to zero when absent.
    #[must_use]
    pub(crate) fn duration_ms(&self, key: &str) -> u128 {
        self.durations_ms.get(key).copied().unwrap_or(0)
    }
}

/// Display key shared by duration lookup, report paths, and statistics construction.
///
/// The unit path disambiguates equal titles in different sources; no escaping or uniqueness
/// validation is performed on authored titles or path strings.
#[must_use]
pub(crate) fn result_key(result: &CaseResult) -> String {
    format!("{}::{}", result.unit_path.display(), result.display_path())
}

/// Failed and blocked outcomes trigger fail-fast; source/runtime skips do not.
#[must_use]
pub(crate) fn result_is_failure(result: &CaseResult) -> bool {
    matches!(
        result.outcome,
        CaseOutcome::Failed { .. } | CaseOutcome::Blocked { .. }
    )
}

/// Absorb one executed case batch: stamp the unit path on every result, note
/// per-case durations, and extend `report`. Returns the `fail_fast` stop
/// signal: true when the batch holds a failure or block. Every result in the batch receives the
/// same elapsed wall milliseconds; callers currently pass one selected case per batch. Existing
/// durations with the same display key are replaced, and result order is preserved.
pub(crate) fn record_case_results(
    report: &mut ProbaReport,
    metadata: &mut RunMetadata,
    mut one: ProbaReport,
    unit_path: &Path,
    elapsed_ms: u128,
) -> bool {
    for result in &mut one.results {
        result.unit_path = unit_path.to_path_buf();
        metadata.record_duration(result, elapsed_ms);
    }
    let stop = one.results.iter().any(result_is_failure);
    report.results.extend(one.results);
    stop
}

/// Render the selected report in its existing order, using zero for missing wall durations.
///
/// Text listings contain only paths. Execution reports replay failed-case output regardless of
/// `nocapture`; successful-case output is replayed only when requested, after execution rather
/// than streamed live. Block/skip rows print reasons but do not replay output. JSON delegates to
/// its own renderer and does not replay captured output even with `nocapture`.
pub(crate) fn print_report(
    report: &ProbaReport,
    nocapture: bool,
    json: bool,
    metadata: &RunMetadata,
    list: bool,
) {
    if json {
        print_json_report(report, metadata, list);
        return;
    }
    emit_text_report(
        report,
        nocapture,
        metadata,
        list,
        |line| println!("{line}"),
        |line| eprintln!("{line}"),
    );
}

/// Stream text report lines to caller-supplied stdout/stderr sinks in exact emission order.
pub(crate) fn emit_text_report(
    report: &ProbaReport,
    nocapture: bool,
    metadata: &RunMetadata,
    list: bool,
    mut on_stdout: impl FnMut(&str),
    mut on_stderr: impl FnMut(&str),
) {
    for result in &report.results {
        let path = result_key(result);
        let duration = metadata.duration_ms(&path);
        if list {
            on_stdout(&path);
            continue;
        }
        match &result.outcome {
            CaseOutcome::Passed => {
                on_stdout(&format!("ok   {path} ({duration} ms)"));
                if nocapture {
                    replay_output(result, &mut on_stdout, &mut on_stderr);
                }
            }
            CaseOutcome::Failed { message } => {
                // Always show failure detail so CI can name the case.
                on_stdout(&format!("FAIL {path} ({duration} ms)"));
                replay_output(result, &mut on_stdout, &mut on_stderr);
                on_stderr(&format!("  {message}"));
            }
            CaseOutcome::Blocked { reason } => {
                on_stdout(&format!("block {path} ({duration} ms)"));
                on_stderr(&format!("  {reason}"));
            }
            CaseOutcome::Skipped { reason } => {
                on_stdout(&format!("skip {path} ({reason}; {duration} ms)"));
            }
        }
    }
    if !list {
        on_stdout(&format_summary(report));
    }
}

/// Normalize a blocking explanation for census grouping by stripping a trailing unit-path-like
/// suffix and known diagnostic prefixes. This is a text heuristic, not a stable diagnostic code;
/// unrecognized wording remains its own group.
#[must_use]
pub(crate) fn blocking_gap(reason: &str) -> String {
    classify_blocking_gap(strip_trailing_unit_path(reason))
}

/// Remove the final ` (...)` suffix, assuming it is the path added to a synthesized block.
///
/// This does not parse or verify a path, so a naturally parenthesized reason is trimmed too.
fn strip_trailing_unit_path(reason: &str) -> &str {
    if let Some(start) = reason.rfind(" (")
        && reason.ends_with(')')
    {
        return reason[..start].trim();
    }
    reason.trim()
}

/// Collapse recognized lowering/validation message prefixes and broad missing-fact cases.
/// Unrecognized messages are retained after trimming; no diagnostic catalog lookup occurs.
fn classify_blocking_gap(reason: &str) -> String {
    if let Some(rest) = reason.strip_prefix("unsupported MIR lowering: ") {
        return rest.trim().to_owned();
    }
    if let Some(rest) = reason.strip_prefix("MIR lowering failed: unsupported MIR lowering: ") {
        return rest.trim().to_owned();
    }
    if let Some(rest) = reason.strip_prefix("invalid MIR: ") {
        return rest.trim().to_owned();
    }
    if reason.starts_with("faberscript unsupported:") {
        return reason.trim().to_owned();
    }
    if reason.contains("missing type information for MIR lowering") {
        return "missing type information for MIR lowering".to_owned();
    }
    if let Some(rest) = reason.strip_prefix("clif target declines: ") {
        // The JIT's refusal repeats its shape after `; gaps:`; group by the first shape.
        return rest
            .split("; gaps:")
            .next()
            .unwrap_or(rest)
            .trim()
            .to_owned();
    }
    if reason.contains("no lowered MIR function") {
        return "no lowered MIR function".to_owned();
    }
    if reason.contains("unit failed to link/lower") {
        return "unit failed to link/lower".to_owned();
    }
    reason.trim().to_owned()
}

/// Construct the ordinary JSON test report, distinct from the diagnostic statistics artifact.
///
/// Cases retain report order. List mode labels every row `listed` and clears gap/census details,
/// but counts and `success` still use the underlying synthetic skipped outcomes. Missing case
/// durations are zero; reasons remain null for passed cases. Empty-run exit policy is applied
/// by the command, not by this report's `success` field.
#[must_use]
pub(crate) fn json_report_value(
    report: &ProbaReport,
    metadata: &RunMetadata,
    list: bool,
) -> serde_json::Value {
    let cases: Vec<_> = report
        .results
        .iter()
        .map(|result| {
            let path = result_key(result);
            let (status, reason, gap) = match &result.outcome {
                CaseOutcome::Passed => ("passed", None, None),
                CaseOutcome::Failed { message } => ("failed", Some(message.as_str()), None),
                CaseOutcome::Blocked { reason } => {
                    ("blocked", Some(reason.as_str()), Some(blocking_gap(reason)))
                }
                CaseOutcome::Skipped { reason } => ("skipped", Some(reason.as_str()), None),
            };
            serde_json::json!({
                "path": path,
                "unit": result.unit_path,
                "name": result.name,
                "suite": result.suite_path,
                "status": if list { "listed" } else { status },
                "duration_ms": metadata.duration_ms(&path),
                "reason": reason,
                "gap": if list { None } else { gap },
            })
        })
        .collect();
    serde_json::json!({
        "success": report.success(),
        "passed": report.passed(),
        "failed": report.failed(),
        "blocked": report.blocked(),
        "skipped": report.skipped(),
        "cases": cases,
        "census": json_census_value(report, list),
    })
}

/// Build blocked-case detail in report order and gap groups in lexical gap order.
///
/// Each group's case keys are sorted without deduplication. Listing returns empty census arrays
/// because no lowering/execution gap was observed.
#[must_use]
pub(crate) fn json_census_value(report: &ProbaReport, list: bool) -> serde_json::Value {
    if list {
        return serde_json::json!({
            "blocked": [],
            "gaps": [],
        });
    }
    let blocked: Vec<_> = report
        .results
        .iter()
        .filter_map(|result| match &result.outcome {
            CaseOutcome::Blocked { reason } => Some(serde_json::json!({
                "path": result_key(result),
                "unit": result.unit_path,
                "name": result.name,
                "suite": result.suite_path,
                "gap": blocking_gap(reason),
                "reason": reason,
            })),
            _ => None,
        })
        .collect();
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for item in &blocked {
        let Some(gap) = item.get("gap").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(path) = item.get("path").and_then(serde_json::Value::as_str) else {
            continue;
        };
        grouped
            .entry(gap.to_owned())
            .or_default()
            .push(path.to_owned());
    }
    let gaps: Vec<_> = grouped
        .into_iter()
        .map(|(gap, mut cases)| {
            cases.sort();
            serde_json::json!({
                "gap": gap,
                "count": cases.len(),
                "cases": cases,
            })
        })
        .collect();
    serde_json::json!({
        "blocked": blocked,
        "gaps": gaps,
    })
}

/// Pretty-print one ordinary JSON report to stdout; serialization failure exits as software error.
fn print_json_report(report: &ProbaReport, metadata: &RunMetadata, list: bool) {
    match serde_json::to_string_pretty(&json_report_value(report, metadata, list)) {
        Ok(json) => println!("{json}"),
        Err(error) => {
            eprintln!("failed to serialize test report: {error}");
            exit_status::exit_software();
        }
    }
}

/// Replay captured stdout entries, then stderr entries; cross-stream interleaving is lost.
/// Each entry gains a newline, including unfinished raw stdout fragments, so replay is not a
/// byte-for-byte recording of the original streams.
fn replay_output(
    result: &CaseResult,
    on_stdout: &mut impl FnMut(&str),
    on_stderr: &mut impl FnMut(&str),
) {
    for line in &result.stdout {
        on_stdout(line);
    }
    for line in &result.stderr {
        on_stderr(line);
    }
}
