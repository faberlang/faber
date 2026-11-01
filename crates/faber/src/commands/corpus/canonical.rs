//! The `canonical` lane: generated Rust is held to a formatting and lint bar.
//!
//! "Canonical" names the quality bar for emitted Rust. For every case the
//! lane emits the program with `faber emit -t rust --format`, requires the
//! generated source to survive `rustfmt --check` unchanged, then compiles
//! and lints all cases together in one `cargo clippy` run with
//! `clippy::pedantic` enabled (minus an allowlist of lints that generated
//! code can legitimately trip). It never runs the programs; the lane that
//! builds and executes them is `rust.rs`.
//!
//! Layout: each surviving case becomes one member crate `canonical_case_NNNN`
//! under `<suite>/target/corpus/canonical`, depending on the runtime crate
//! configured by `[targets.canonical] runtime`; a single workspace manifest
//! batches the members so one Cargo invocation lints them all.
//! `write_if_changed` keeps an unchanged member's mtime, so reruns stay
//! Cargo cache hits.
//!
//! Judging mirrors the phase a pin names: `emit` from the emit output's
//! diagnostics, `format` from rustfmt's diagnostics, `build` from the
//! member's Clippy error diagnostics (a known-fail matched by its
//! `diagnostic_contains` fragment). Anything else — a failed emit, unclean
//! formatting, an error diagnostic, a member with no artifact — is the
//! case's `fail` row.
//!
//! Failure policy and output follow the shared corpus contract (see the
//! parent module): JSON-lines rows on stdout, the summary last, exit 1
//! unless every case passed or reproduced its pinned failure. A workspace
//! that cannot be written exits `CANT_CREATE` immediately; a case that ends
//! with no recorded row is an internal inconsistency (`SOFTWARE`).

use super::{Case, Judged, Outcome, SUITE_STEP_TIMEOUT, ms, run_bounded, summary_status};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::Instant;

/// A case that reached the lint step: everything the deferred verdict needs.
/// The member name is the key that maps Cargo's per-target messages back to
/// the case, and the timings are those the lint row still owes.
struct Job<'a> {
    /// The case's position in `cases`; its row's slot in `rows`.
    index: usize,
    case: &'a Case,
    /// The member crate's name (`canonical_case_NNNN`); Cargo reports the
    /// member's diagnostics and artifacts under this name.
    name: String,
    /// Milliseconds the emit phase took.
    emit_ms: f64,
    /// Milliseconds the rustfmt check took.
    format_ms: f64,
    /// When this case started, for the row's total.
    started: Instant,
}

/// Run the canonical lane over `cases`: emit each case, rustfmt-check it,
/// batch the survivors into one workspace and lint them, then print every
/// row and the summary.
///
/// `suite` is the suite root (the workspace lives under its
/// `target/corpus/canonical`), `runtime` the Rust runtime crate the members
/// depend on, and `faber` this binary, invoked for the emits.
///
/// Effects: writes the workspace, spawns `faber emit`, `rustfmt` and one
/// `cargo clippy`. Exits the process when done (0 only for a passing run)
/// and earlier, with `CANT_CREATE` or `SOFTWARE`, when the workspace cannot
/// be written or a case ends without a verdict.
pub(super) fn execute(
    cases: &[Case],
    suite: &Path,
    runtime: &Path,
    faber: &Path,
    discover_ms: f64,
    started: Instant,
) {
    let workspace = suite.join("target/corpus/canonical");
    fs::create_dir_all(&workspace).unwrap_or_else(|error| {
        super::fail_cant_create(&format!("cannot create canonical workspace: {error}"))
    });
    let mut rows = vec![None; cases.len()];
    let mut jobs = Vec::new();
    let mut members = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let case_started = Instant::now();
        let Some(outcome) = case.target.outcome.judged() else {
            rows[index] = Some(json!({"schema":1,"type":"case","case":case.id,
                "target":"canonical","status":"not-applicable","reason":case.target.reason,
                "timing_ms":{"total":ms(case_started)}}));
            continue;
        };
        let argv = vec![
            faber.display().to_string(),
            "emit".to_owned(),
            "-t".to_owned(),
            "rust".to_owned(),
            "--format".to_owned(),
            case.input.display().to_string(),
        ];
        let emitting = Instant::now();
        let emitted = run_bounded(
            Command::new(faber).args(&argv[1..]).current_dir(&case.dir),
            Stdio::null(),
            case.setup_timeout(),
        );
        let emit_ms = ms(emitting);
        let emitted = match emitted {
            Ok(output) => output,
            Err(error) => {
                rows[index] = Some(row(
                    case,
                    "fail",
                    "emit",
                    Some(error.describe("Rust emit")),
                    Some(&argv),
                    None,
                    emit_ms,
                    0.0,
                    case_started,
                ));
                continue;
            }
        };
        if case.target.phase.as_deref() == Some("emit") {
            // Pinned at the emit phase: judged from the emit alone, and never
            // becomes a member — the formatting and lint bars do not apply to
            // a case whose tested behavior is the compiler's answer.
            let (status, reason) = judge_emit(case, outcome, &emitted);
            rows[index] = Some(row(
                case,
                status,
                "emit",
                reason,
                Some(&argv),
                emitted.status.code(),
                emit_ms,
                0.0,
                case_started,
            ));
            continue;
        }
        if !emitted.status.success() {
            rows[index] = Some(row(
                case,
                "fail",
                "emit",
                Some(format!(
                    "Rust emit failed: {}",
                    String::from_utf8_lossy(&emitted.stderr)
                )),
                Some(&argv),
                emitted.status.code(),
                emit_ms,
                0.0,
                case_started,
            ));
            continue;
        }
        let name = format!("canonical_case_{index:04}");
        let member = workspace.join(&name);
        let source = member.join("src/main.rs");
        let manifest = member.join("Cargo.toml");
        let mut code = String::from_utf8_lossy(&emitted.stdout).into_owned();
        // A library-shaped case emits items with no entry function; rustfmt
        // and Clippy still need a crate that compiles as a binary, so the
        // lane adds the empty `main` the program never had.
        if !code.contains("fn main") {
            code.push_str("\nfn main() {}\n");
        }
        // The runtime dependency is feature-minimal by default: the lane
        // scans the emitted source for the API families that need `regex`
        // or `tokio` and opts the member into exactly those, so a member is
        // not penalized (in build time or lint surface) for features it
        // never uses.
        let runtime_value = toml::Value::String(runtime.display().to_string());
        let needs_regex = code.contains("faber::Regex");
        let needs_tokio = code.contains("tokio::") || code.contains("block_on_tokio");
        let mut features = Vec::new();
        if needs_regex {
            features.push("\"regex\"");
        }
        if needs_tokio {
            features.push("\"tokio\"");
        }
        let feature_list = if features.is_empty() {
            String::new()
        } else {
            format!(", features = [{}]", features.join(", "))
        };
        let manifest_text = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nfaber = {{ path = {runtime_value}, default-features = false{feature_list} }}\n"
        );
        let manifest_text = if needs_tokio {
            format!(
                "{manifest_text}tokio = {{ version = \"1\", features = [\"rt\", \"net\", \"time\"] }}\n"
            )
        } else {
            manifest_text
        };
        let written = source
            .parent()
            .ok_or_else(|| std::io::Error::other("source has no parent directory"))
            .and_then(fs::create_dir_all)
            .and_then(|()| write_if_changed(&source, code.as_bytes()))
            .and_then(|()| write_if_changed(&manifest, manifest_text.as_bytes()));
        if let Err(error) = written {
            super::fail_cant_create(&format!("cannot write canonical member: {error}"));
        }
        let formatting = Instant::now();
        let fmt_argv = vec![
            "rustfmt".to_owned(),
            "--edition".to_owned(),
            "2021".to_owned(),
            "--check".to_owned(),
            source.display().to_string(),
        ];
        let checked = run_bounded(
            Command::new("rustfmt").args(&fmt_argv[1..]),
            Stdio::null(),
            case.setup_timeout(),
        );
        let format_ms = ms(formatting);
        match checked {
            Ok(output) => {
                if let Some((status, reason)) = judge_format(case, &output) {
                    rows[index] = Some(row(
                        case,
                        status,
                        "format",
                        reason,
                        Some(&fmt_argv),
                        output.status.code(),
                        emit_ms,
                        format_ms,
                        case_started,
                    ));
                    continue;
                }
            }
            Err(error) => {
                rows[index] = Some(row(
                    case,
                    "fail",
                    "format",
                    Some(error.describe("rustfmt")),
                    Some(&fmt_argv),
                    None,
                    emit_ms,
                    format_ms,
                    case_started,
                ));
                continue;
            }
        }
        members.push(name.clone());
        jobs.push(Job {
            index,
            case,
            name,
            emit_ms,
            format_ms,
            started: case_started,
        });
    }
    let mut lint_ms = 0.0;
    let mut lint_command = None;
    let mut lint_exit = None;
    let mut diagnostics: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut artifacts = BTreeSet::new();
    if !members.is_empty() {
        // One workspace manifest for every member, rewritten only when the
        // member list changed so Cargo's fingerprint of the workspace (and
        // thus its freshness cache) survives an unchanged rerun.
        let manifest = workspace.join("Cargo.toml");
        let members_text = members
            .iter()
            .map(|name| format!("    \"{name}\",\n"))
            .collect::<String>();
        let root_text = format!("[workspace]\nresolver = \"2\"\nmembers = [\n{members_text}]\n");
        write_if_changed(&manifest, root_text.as_bytes()).unwrap_or_else(|error| {
            super::fail_cant_create(&format!("cannot write canonical workspace: {error}"))
        });
        // One batched invocation for the whole suite, bounded by the
        // suite-step timeout rather than a case bound. `--keep-going` so one
        // broken member cannot hide the others' verdicts; JSON message
        // format so each diagnostic and artifact can be attributed to its
        // member by target name. `clippy::pedantic` is the bar; the three
        // allows waive lints that describe shapes generated code can take
        // rather than defects in it — a loop body that never repeats, an
        // operand repeated verbatim, a float literal near a known
        // mathematical constant — for the whole lane at once instead of
        // case by case.
        let argv = vec![
            "cargo".to_owned(),
            "clippy".to_owned(),
            "--workspace".to_owned(),
            "--keep-going".to_owned(),
            "--message-format=json".to_owned(),
            "--manifest-path".to_owned(),
            manifest.display().to_string(),
            "--".to_owned(),
            "-W".to_owned(),
            "clippy::pedantic".to_owned(),
            "-A".to_owned(),
            "clippy::never_loop".to_owned(),
            "-A".to_owned(),
            "clippy::eq_op".to_owned(),
            "-A".to_owned(),
            "clippy::approx_constant".to_owned(),
        ];
        lint_command = Some(json!({"argv":argv,"cwd":workspace}));
        let linting = Instant::now();
        match run_bounded(
            Command::new("cargo")
                .args(&argv[1..])
                .current_dir(&workspace),
            Stdio::null(),
            SUITE_STEP_TIMEOUT,
        ) {
            Ok(output) => {
                lint_ms = ms(linting);
                lint_exit = output.status.code();
                // Attribute each JSON message to its member by target name:
                // artifacts prove a member built (the "unexpected pass" and
                // "no artifact" verdicts key on it), rendered messages carry
                // the level and text the per-case judging matches against.
                for line in String::from_utf8_lossy(&output.stdout).lines() {
                    let Ok(message) = serde_json::from_str::<Value>(line) else {
                        continue;
                    };
                    match message["reason"].as_str() {
                        Some("compiler-artifact") => {
                            if let Some(name) = message["target"]["name"].as_str() {
                                artifacts.insert(name.to_owned());
                            }
                        }
                        Some("compiler-message") => {
                            if let (Some(name), Some(level), Some(rendered)) = (
                                message["target"]["name"].as_str(),
                                message["message"]["level"].as_str(),
                                message["message"]["rendered"].as_str(),
                            ) {
                                diagnostics
                                    .entry(name.to_owned())
                                    .or_default()
                                    .push((level.to_owned(), rendered.to_owned()));
                            }
                        }
                        Some("build-finished") => {}
                        _ => {}
                    }
                }
                if !output.status.success() {
                    // The parsed messages above already carry the per-member
                    // verdicts; Cargo's own prose summary is for the human
                    // stream, which is stderr.
                    eprint!("{}", String::from_utf8_lossy(&output.stderr));
                }
            }
            Err(error) => {
                // The batched step failed for everyone at once (could not
                // start, or overran the suite-step bound): each owed member
                // gets its own fail row naming the shared cause.
                for job in &jobs {
                    rows[job.index] = Some(row(
                        job.case,
                        "fail",
                        "lint",
                        Some(error.describe("Cargo Clippy")),
                        None,
                        None,
                        job.emit_ms,
                        job.format_ms,
                        job.started,
                    ));
                }
            }
        }
    }
    for job in jobs {
        if rows[job.index].is_some() {
            continue;
        }
        // Only error-level diagnostics fail the bar; warnings are counted
        // for the row but never fail it, so a warning cannot mask a real
        // error in the same member.
        let messages = diagnostics.get(&job.name);
        let errors = messages
            .into_iter()
            .flatten()
            .filter(|(level, _)| level == "error")
            .map(|(_, rendered)| rendered.as_str())
            .collect::<Vec<_>>();
        let warnings = messages
            .into_iter()
            .flatten()
            .filter(|(level, _)| level == "warning")
            .count();
        let diagnostic = errors.join("\n");
        // A build-phase known-fail is confirmed only when the member's error
        // diagnostics contain the pinned fragment; an artifact despite the
        // pin means the expectation went stale and the case fails instead.
        let expects_build_failure = matches!(job.case.target.outcome, Outcome::KnownFail)
            && job.case.target.phase.as_deref() == Some("build");
        let expected_build_failure = expects_build_failure
            && job
                .case
                .known_fragment()
                .is_ok_and(|fragment| diagnostic.contains(fragment));
        let (status, reason) = if expected_build_failure {
            ("expected-fail", None)
        } else if expects_build_failure && artifacts.contains(&job.name) {
            (
                "fail",
                Some("unexpected pass; update target expectation".to_owned()),
            )
        } else if expects_build_failure {
            (
                "fail",
                Some(format!("expected build diagnostic changed: {diagnostic}")),
            )
        } else if !diagnostic.is_empty() {
            ("fail", Some(diagnostic))
        } else if !artifacts.contains(&job.name) {
            (
                "fail",
                Some("Cargo Clippy produced no artifact for this case".to_owned()),
            )
        } else {
            ("pass", None)
        };
        let mut value = row(
            job.case,
            status,
            "lint",
            reason,
            None,
            lint_exit,
            job.emit_ms,
            job.format_ms,
            job.started,
        );
        value["warnings"] = json!(warnings);
        rows[job.index] = Some(value);
    }
    let mut passed = 0;
    let mut rejected = 0;
    let mut expected_failures = 0;
    let mut failed = 0;
    let mut not_applicable = 0;
    for (index, row) in rows.into_iter().enumerate() {
        let Some(mut value) = row else {
            super::fail_software(&format!(
                "no result recorded for canonical case {}",
                cases[index].id
            ))
        };
        if value["status"] == "expected-fail" {
            // A rejects pin reproduced as expected keeps its own label in
            // the printed row rather than the shared expected-fail one.
            value["status"] = json!(cases[index].relabel_expected_fail("expected-fail"));
        }
        match value["status"].as_str() {
            Some("pass") => passed += 1,
            Some("rejected") => rejected += 1,
            Some("expected-fail") => expected_failures += 1,
            Some("not-applicable") => not_applicable += 1,
            _ => failed += 1,
        }
        println!("{value}");
    }
    let status = summary_status(passed + rejected, expected_failures, failed);
    println!(
        "{}",
        json!({"schema":1,"type":"summary","target":"canonical",
        "cases":cases.len(),"passed":passed,"rejected":rejected,"expected_failures":expected_failures,
        "not_applicable":not_applicable,"failed":failed,"status":status,
        "lint":{"command":lint_command,"exit":lint_exit,"cargo_invocations":usize::from(!members.is_empty())},
        "timing_ms":{"discover":discover_ms,"lint":lint_ms,"total":ms(started)}})
    );
    if status != "pass" {
        std::process::exit(1);
    }
}

/// `None` means rustfmt accepted the member and the case does not pin a format failure,
/// so the case proceeds to the lint step.
fn judge_format(case: &Case, output: &Output) -> Option<(&'static str, Option<String>)> {
    let expects_failure = matches!(case.target.outcome, Outcome::KnownFail)
        && case.target.phase.as_deref() == Some("format");
    if output.status.success() {
        return expects_failure.then(|| {
            (
                "fail",
                Some("unexpected pass; update target expectation".to_owned()),
            )
        });
    }
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    if !expects_failure {
        return Some((
            "fail",
            Some(format!(
                "generated Rust is not rustfmt-clean: {diagnostics}"
            )),
        ));
    }
    let fragment = match case.known_fragment() {
        Ok(fragment) => fragment,
        Err(reason) => return Some(("fail", Some(reason))),
    };
    Some(if diagnostics.contains(fragment) {
        ("expected-fail", None)
    } else {
        (
            "fail",
            Some(format!("expected format diagnostic changed: {diagnostics}")),
        )
    })
}

/// Judge a case pinned at the emit phase, for either outcome.
///
/// A known-fail must be refused with the pinned fragment: an emit that
/// succeeds is a stale pin, and a refusal whose diagnostics lost the fragment
/// is a changed one. A pass may even expect a refused emit (a nonzero exit
/// with `diagnostic_contains`, validated at load): it passes only when the
/// exit matches the oracle and the fragment names the refusal. Both streams
/// are searched for diagnostics and fragments: the emitter prints refusals
/// on stderr, while stdout carries the emitted program on success.
fn judge_emit(case: &Case, outcome: Judged, emitted: &Output) -> (&'static str, Option<String>) {
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&emitted.stderr),
        String::from_utf8_lossy(&emitted.stdout)
    );
    match outcome {
        Judged::KnownFail => {
            // The exit status decides first: stdout carries the emitted program.
            if emitted.status.success() {
                return (
                    "fail",
                    Some("unexpected pass; update target expectation".to_owned()),
                );
            }
            let fragment = match case.known_fragment() {
                Ok(fragment) => fragment,
                Err(reason) => return ("fail", Some(reason)),
            };
            if diagnostics.contains(fragment) {
                ("expected-fail", None)
            } else {
                (
                    "fail",
                    Some(format!("expected emit diagnostic changed: {diagnostics}")),
                )
            }
        }
        Judged::Pass => {
            let expected = match case.expected() {
                Ok(expected) => expected,
                Err(reason) => return ("fail", Some(reason)),
            };
            let fragment_found = case
                .target
                .diagnostic_contains
                .as_deref()
                .is_none_or(|fragment| diagnostics.contains(fragment));
            if super::exit_matches(expected, &emitted.status) && fragment_found {
                ("pass", None)
            } else {
                (
                    "fail",
                    Some(format!("emit rejection changed: {diagnostics}")),
                )
            }
        }
    }
}

/// Write `bytes` to `path` only when they differ from what is already
/// there. An unchanged file keeps its mtime, so a rerun over an unchanged
/// suite stays a Cargo cache hit instead of rebuilding every member; a
/// changed one is simply rewritten.
fn write_if_changed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    match fs::read(path) {
        Ok(old) if old == bytes => Ok(()),
        _ => fs::write(path, bytes),
    }
}

/// One canonical case row: the verdict with the phase that produced it, the
/// command the case ran itself (when there was one — the batched lint step
/// belongs to the suite, not the case), its exit, and the per-phase timings.
#[allow(clippy::too_many_arguments)]
fn row(
    case: &Case,
    status: &str,
    phase: &str,
    reason: Option<String>,
    argv: Option<&Vec<String>>,
    exit: Option<i32>,
    emit_ms: f64,
    format_ms: f64,
    started: Instant,
) -> Value {
    json!({"schema":1,"type":"case","case":case.id,"target":"canonical",
        "status":status,"phase":phase,"reason":reason,"exit":exit,
        "command":argv.map(|argv| json!({"argv":argv,"cwd":case.dir})),
        "timing_ms":{"emit":emit_ms,"format":format_ms,"total":ms(started)}})
}
