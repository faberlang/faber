//! Formatting and compile/lint quality checks for the feature-gated `canonical` corpus lane.
//!
//! Consumes cases and runtime paths already resolved by the parent loader, plus the current faber
//! executable. Emits Rust through `faber emit -t rust --format`; cases not settled at emit are
//! staged as binary member crates, checked with `rustfmt --check`, then batched into one Cargo
//! workspace. By default no program runs. An explicit passing `phase = "run"` pin also builds
//! that member and compares its runtime exit/stdout/stderr with the case's oracles after linting.
//!
//! Owns staging and phase-specific verdicts, not manifest admission, source analysis, or child
//! timeout plumbing. The parent module owns `Case`, pin validation, `run_bounded`, and summary
//! policy. Each surviving member's `canonical_case_NNNN` name maps Cargo target messages to the
//! original case index. Rows remain in input order even though verdicts arrive in different phases.
//!
//! Workspace files live under the suite workspace's `canonical/` (`suite_workspace`), with the configured Rust runtime
//! as dependency `faber`. Unchanged source/manifests retain their mtimes; old member directories
//! are not removed, but the new workspace member list contains only this run's lint candidates.
//! Emission and formatting use case setup bounds; the single Cargo invocation uses the shared
//! suite-step bound and `--keep-going`. Output capture and timeout kills use the parent's runner.
//!
//! Clippy enables pedantic warnings and explicitly allows three generated-code lint shapes.
//! Warnings are counted, not failures: ordinary lint success requires an artifact and no captured
//! error-level diagnostic for that member. Failure pins must reproduce their diagnostic fragment
//! at emit, format, or build; stale pins fail. Cargo's overall exit is recorded in the summary,
//! while per-member diagnostics/artifacts determine completed-child verdicts.
//!
//! Prints schema-1 case rows and a final summary on stdout; Cargo's failure prose goes to stderr.
//! Child start/timeouts and unexpected phase failures become failing rows. Workspace write errors
//! exit with `CANT_CREATE`; an unfilled row is an internal error (`SOFTWARE`). Completion returns
//! normally only for a passing summary; failure or no applicable cases exits 1.

#[path = "canonical_run.rs"]
mod run;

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
    /// Validated case and selected canonical pin; borrowed until its deferred verdict is written.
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

/// Emit, format-check, and batch-lint resolved cases, then print case rows and a summary.
///
/// `suite` and `faber` come from command path resolution; `runtime` is the loader-selected Cargo
/// dependency directory. Cases must have passed canonical pin admission in the parent loader.
/// `discover_ms` is discovery time in milliseconds; `started` anchors the whole command, not just
/// this lane. An empty/all-not-applicable slice produces a nonpassing summary. Case arguments,
/// stdin, and runtime output goldens apply only to explicit passing run-phase pins.
///
/// Not-applicable cases become rows immediately. Emit pins stop before staging; formatting
/// failures or stale format pins stop before Cargo membership. Each remaining job owns one row
/// index and a unique Cargo target name. A build pin is judged at the lint step using member error
/// text; ordinary success additionally requires a compiler artifact. Warnings only increment the
/// row's count. Lint commands/exits/timing are suite-wide, while emit/format fields are per case.
///
/// # Errors
///
/// Child I/O/timeouts and unmet pins become failing rows. Writes create/update persistent workspace
/// files directly and exit with `CANT_CREATE` on error, without rollback. Missing final rows exit
/// with `SOFTWARE`. A nonpassing summary exits 1; success returns normally. This function prints
/// results rather than returning them and launches faber, rustfmt, and one batched Cargo Clippy
/// child, plus one Cargo build and executable for each passing run-phase pin that survives lint.
pub(super) fn execute(
    cases: &[Case],
    suite: &Path,
    runtime: &Path,
    faber: &Path,
    discover_ms: f64,
    started: Instant,
) {
    let workspace = super::suite_workspace(suite).join("canonical");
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
        if let Some((status, reason)) = super::judge_reject_tokens(case, &emitted) {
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
        // Every member is a binary crate even when the source has no entry. Add a no-op entry
        // when this textual scan finds no `fn main`; this is a heuristic, not Rust syntax parsing.
        if !code.contains("fn main") {
            code.push_str("\nfn main() {}\n");
        }
        let modules = if case.input.is_file() {
            let raw_source = match fs::read_to_string(&case.input) {
                Ok(source) => source,
                Err(error) => {
                    rows[index] = Some(row(
                        case,
                        "fail",
                        "emit",
                        Some(format!(
                            "cannot read Faber source for sibling modules: {error}"
                        )),
                        Some(&argv),
                        None,
                        emit_ms,
                        0.0,
                        case_started,
                    ));
                    continue;
                }
            };
            match super::sibling::stage_rust_modules(
                faber,
                &case.input,
                &raw_source,
                &code,
                &case.dir,
                case.setup_timeout(),
                true,
            ) {
                Ok(modules) => modules,
                Err(error) => {
                    rows[index] = Some(row(
                        case,
                        "fail",
                        "emit",
                        Some(error),
                        Some(&argv),
                        None,
                        emit_ms,
                        0.0,
                        case_started,
                    ));
                    continue;
                }
            }
        } else {
            Vec::new()
        };
        for module in &modules {
            code.push_str(&format!("\nmod {};\n", module.name));
        }
        // Avoid enabling heavyweight runtime features on every member. These substring probes
        // approximate emitted API usage; they are not dependency analysis. Tokio references also
        // need a direct dependency because the member, not just its runtime, names that crate.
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
            .and_then(|()| write_if_changed(&manifest, manifest_text.as_bytes()))
            .and_then(|()| {
                let parent = source
                    .parent()
                    .ok_or_else(|| std::io::Error::other("source has no parent directory"))?;
                for module in &modules {
                    write_if_changed(
                        &parent.join(format!("{}.rs", module.name)),
                        module.code.as_bytes(),
                    )?;
                }
                Ok(())
            });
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
        // Batch only surviving members. Preserve unchanged manifest bytes/mtime so staging
        // alone does not invalidate Cargo's freshness checks; this does not guarantee a cache hit.
        let manifest = workspace.join("Cargo.toml");
        let members_text = members
            .iter()
            .map(|name| format!("    \"{name}\",\n"))
            .collect::<String>();
        let root_text = format!("[workspace]\nresolver = \"2\"\nmembers = [\n{members_text}]\n");
        write_if_changed(&manifest, root_text.as_bytes()).unwrap_or_else(|error| {
            super::fail_cant_create(&format!("cannot write canonical workspace: {error}"))
        });
        // `--keep-going` lets unrelated members produce evidence after one fails; JSON target
        // names make that evidence attributable without guessing from Cargo's human summary.
        // Use the suite bound because this invocation covers every member. Pedantic lints are
        // enabled as warnings, not denied. The three explicit allows waive nonrepeating loops,
        // identical operands, and approximate mathematical constants across generated sources.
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
                // Target names, rather than package IDs or stream order, associate evidence
                // with staged members. Unparseable lines and messages without the required
                // fields are ignored; absence of an artifact/error later fails that member closed.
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
        // A matching build-error fragment reproduces the pin. Without that match, an artifact
        // indicates an unexpected pass; no artifact instead means the expected diagnostic changed.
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
        let mut value = if status == "pass" && job.case.target.phase.as_deref() == Some("run") {
            run::execute(&job, &workspace)
        } else {
            row(
                job.case,
                status,
                "lint",
                reason,
                None,
                lint_exit,
                job.emit_ms,
                job.format_ms,
                job.started,
            )
        };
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

/// Decide whether the rustfmt check has completed this case's verdict.
///
/// `None` means rustfmt succeeded and no format-failure pin was expected, so linting may proceed.
/// Otherwise returns a terminal status/reason: a matching failure pin is `expected-fail`, success
/// against that pin is stale, and every other formatting failure is `fail`. Failure diagnostics
/// combine lossy stderr then stdout for fragment matching; they need not be UTF-8. Process-launch
/// errors/timeouts are handled by the caller, not by this judge.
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
/// are searched as lossy text, concatenating stderr before stdout. The emitter normally prints
/// refusals on stderr, while stdout carries emitted source on success. Other output-oracle fields
/// are not compared here: a pass pin checks only exit status and its optional diagnostic fragment.
/// Returns a verdict/reason without printing; the caller relabels reproduced `rejects` pins.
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

/// Write new bytes only if a read did not find identical contents.
///
/// An unchanged file keeps its mtime, avoiding unnecessary Cargo invalidation during staging.
/// Read errors take the write path rather than being returned; parent directories must already
/// exist. Changed files are written directly, with no atomic replacement or rollback.
///
/// # Errors
///
/// Returns the write error, if any. A failing write can have already truncated or changed the file.
fn write_if_changed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    match fs::read(path) {
        Ok(old) if old == bytes => Ok(()),
        _ => fs::write(path, bytes),
    }
}

/// Construct one schema-1 canonical case row without printing or deciding its verdict.
///
/// `phase` is the observed step (`emit`, `format`, `lint`, `build`, or `run`), not necessarily the
/// pin's phase: build pins are reported as lint verdicts. `reason == None` means no failure explanation.
/// `argv == None` omits a per-case command, since batched lint belongs to the summary. `exit`
/// is absent for spawn/timeouts or signal termination; lint rows carry the shared Cargo exit, not
/// a member-specific process code. Timings are milliseconds; total includes the wait for batching
/// and other cases, rather than being the sum of emit and format durations.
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
