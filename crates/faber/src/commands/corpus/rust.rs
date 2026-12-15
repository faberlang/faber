//! Batched Rust build and execution for the `faber corpus` Rust executor
//! (external `faber-emit-rust` emitter plugin).
//!
//! The parent `corpus.rs` loads and selects ordered cases with resolved target expectations and
//! runtime paths. This module stages emitted source, builds one synthetic Cargo workspace, and
//! returns results to the CLI as JSON-lines case rows followed by a summary, in input case order.
//! It holds no HIR, MIR, or compiler side tables: emission is delegated to `faber emit -t rust`
//! children, and process timeouts/capture and common expectation rules belong to the parent.
//!
//! Emit failures and emit-phase pins resolve before Cargo. Other successful emissions become
//! members linked to the supplied runtime crate. Runtime features are inferred textually from
//! emitted names; code referencing `faber::` gets a host-dispatch shim and an installation call
//! inserted at the expected literal `main` opening. This is staging for the emitter's output
//! shape, not a general Rust parser. Library-shaped output receives an empty `main`.
//!
//! One `cargo build --workspace --keep-going` supplies per-member artifacts and diagnostics. A
//! member may run only with a current bin-artifact message and an existing executable; the path
//! Cargo reports is authoritative, including when `CARGO_TARGET_DIR` relocates the build output.
//! An old file alone is never accepted. Workspace build timeouts are reported once at leg level
//! instead of being turned into failures for every unbuilt case. Build-failure pins require the
//! member's rendered diagnostic fragment and a nonzero batch exit, rather than merely another
//! member's failure.
//!
//! Successful members are published under `executables/` before a bounded worker pool runs them.
//! Atomic publication avoids partial binaries; fresh artifacts can reuse a metadata receipt, and
//! equal-sized candidates are byte-compared before replacement. This assumes exclusive use of the
//! workspace and no external changes hidden by unchanged size/mtime; there is no workspace lock
//! or content-hash proof. Cargo's message stream supplies the executable location. Workspaces and
//! receipts persist across invocations, but the member list is rebuilt for the current selection.
//!
//! Run cases compare exit status, newline-normalized stdout, exact stderr, and optional fragments;
//! known failures use the parent's run-kind oracles or this executor's stderr-fragment oracle.
//! Fixture/process failures become failing rows; a shared Cargo build timeout is instead a single
//! leg-level summary. Workspace/publication failures terminate with `CANT_CREATE`, missing rows
//! with `SOFTWARE`; build stderr is forwarded without corrupting JSON stdout. The summary counts
//! rejections separately and exits 1 for failures or no applicable cases; a passing invocation
//! returns normally to `cmd_corpus`.

#[cfg(test)]
#[path = "rust_test.rs"]
mod test;

use super::fixture::{Fixture, stdin_stream};
use super::{Case, Outcome, ms, run_bounded, summary_status};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, UNIX_EPOCH};

/// Runtime host-dispatch shim appended when emitted code contains `faber::`.
///
/// The installed dispatcher forwards requests to `faber::leaf::LeafDispatch`. Staging inserts
/// `install()` at the literal `fn main() {` opening, before runtime calls can open conversations.
/// Installation uses `expect`: a runtime that refuses registration makes the binary panic, which
/// the run judge observes as process output/status rather than a staging failure.
const RAW_CORPUS_HOST_DISPATCH: &str = r#"
mod __faber_corpus_host {
    use std::sync::Arc;
    use faber::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};

    #[derive(Clone, Copy, Debug)]
    struct Dispatch;

    impl HostDispatch for Dispatch {
        fn start(&self, request: SermoRequest, responses: ResponseSender, cancellation: Cancellation)
            -> Result<(), DispatchError>
        {
            faber::leaf::LeafDispatch.start(request, responses, cancellation)
        }
    }

    pub fn install() {
        faber::install_host_dispatch(Arc::new(Dispatch)).expect("corpus host dispatch initialization");
    }
}
"#;

/// One bin artifact Cargo reported for a member, and whether Cargo considered
/// it fresh (not recompiled this build) — the fast path the stable-executable
/// cache keys on.
struct CargoArtifact {
    /// The executable path Cargo printed for the member's bin target.
    executable: PathBuf,
    /// Cargo's `fresh` flag from the `compiler-artifact` message.
    fresh: bool,
}

/// What one `cargo build --message-format=json` run said, distilled to what
/// judging needs. Each `compiler-artifact` record proves that member's binary
/// completed, even if the larger build is later interrupted; `build-finished`
/// separately tells whether Cargo reached the end of the message stream.
#[derive(Default)]
struct BuildMessages {
    /// Bin artifacts by member (crate) name; the last message for a name wins.
    artifacts: BTreeMap<String, CargoArtifact>,
    /// Rendered error diagnostics by member name, in message order.
    errors: Vec<(String, String)>,
    /// The `build-finished` success flag; `None` means absent or not a boolean.
    /// The summary exposes whether a flag was parsed, independently of its success value.
    finished: Option<bool>,
}

/// A file's size and modification time (nanoseconds since the Unix epoch).
///
/// Used with Cargo's `fresh` flag to avoid reading executable bytes on repeated builds. This is a
/// cache heuristic, not a digest: same-size edits preserving mtime are not detected. Callers must
/// keep candidate and stable files under the executor's control.
#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
struct FileStamp {
    /// Size in bytes.
    size: u64,
    /// mtime in nanoseconds since the Unix epoch.
    modified_ns: u64,
}

/// JSON metadata record beside a stable executable, recording both files at last publication.
///
/// With a fresh Cargo artifact and matching stamps, publication reuses the stable file without
/// reading either binary. That shortcut assumes no out-of-band edits preserving the stamps. An
/// absent, unreadable, or malformed record instead falls back to comparing equal-sized binaries.
#[derive(Deserialize, Serialize)]
struct StableReceipt {
    /// Stamp of the candidate (Cargo's binary) at publish time.
    candidate: FileStamp,
    /// Stamp of the stable copy at publish time.
    stable: FileStamp,
}

/// One case queued into the batched build, carrying what its row still needs
/// after the build answers (the lane cannot fill the row until then).
struct Job<'a> {
    /// The case's index into `cases`, to place its row.
    index: usize,
    /// The case itself.
    case: &'a Case,
    /// The member's crate name (`corpus_case_NNNN`).
    name: String,
    /// The case's emit milliseconds, replayed into its row.
    emit_ms: f64,
    /// When the case started, for its `total` timing.
    started: Instant,
}

/// A built case queued for independent execution after the shared Cargo step.
struct RunJob<'a> {
    /// The case's index into the ordered report rows.
    index: usize,
    /// The case whose executable was built.
    case: &'a Case,
    /// The stable binary that is safe to execute while Cargo moves on.
    binary: PathBuf,
    /// The case's emit time, retained through the run.
    emit_ms: f64,
    /// Case start instant for total time.
    started: Instant,
    /// Executable publication result.
    cache_state: &'static str,
    /// Executable publication time.
    cache_ms: f64,
    /// Whether Cargo reused the artifact.
    cargo_fresh: bool,
}

/// Bound the one Rust corpus workspace build. A cold full-suite build gets a longer
/// leg-level allowance than the generic suite step, but never runs without a deadline.
const RUST_BUILD_TIMEOUT: Duration = Duration::from_secs(900);

/// Cargo should use the parallelism this host makes available rather than a fixed fan-out.
fn cargo_jobs() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// One machine-readable leg summary replaces per-case failures when the shared Cargo build
/// exceeds its wall-clock allowance.
fn build_timeout_report(elapsed: Duration, cap: Duration, cases: usize) -> Value {
    let elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
    let cap_ms = cap.as_secs_f64() * 1_000.0;
    json!({
        "schema": 1,
        "type": "summary",
        "target": "rust",
        "cases": cases,
        "status": "timeout",
        "timeout": {
            "phase": "build",
            "elapsed_ms": elapsed_ms,
            "cap_ms": cap_ms,
            "message": format!(
                "Rust corpus leg timed out: Cargo build elapsed {:.3}s (cap {:.3}s)",
                elapsed.as_secs_f64(), cap.as_secs_f64()
            )
        }
    })
}

/// Maximum concurrent corpus binaries. A small fixed cap improves wall time
/// without letting a large suite overwhelm a loaded host.
const MAX_CONCURRENT_RUNS: usize = 4;

/// Emit each applicable case, stage cases needing later phases as workspace members, then judge
/// the shared Cargo build and any per-case runs from their process results.
///
/// `cases` must be selected, validated Rust expectations from the parent suite loader, with
/// absolute fixture/working-directory paths. `runtime` must name the resolved Cargo runtime
/// dependency, and `faber` the executable to use for emission. The caller must give this invocation
/// exclusive use of the suite workspace's `rust/`. `discover_ms` and `started` carry discovery
/// time into the final summary rather than excluding work performed before dispatch.
///
/// Three groups resolve per case, before the batch: not-applicable cases
/// record their row immediately, an emit that fails — or cannot even start
/// — fails its case, and a case pinned at `emit` is judged from the emit
/// child (`judge_emit`). Only cases that emitted cleanly join the workspace,
/// so an emission failure never reaches Cargo. After the build,
/// every remaining job is judged from the parsed messages; a job left
/// without a row is an internal inconsistency (`fail_software`), not a
/// silent skip.
///
/// # Effects
///
/// Writes member sources, member manifests and the workspace manifest under
/// the suite workspace's `rust/`, publishes stable executables, and runs one
/// `faber emit` child per applicable case, one `cargo build`, and one stable
/// executable per running case. Does not launch Cargo when no case survives emit staging, though
/// it still creates the workspace directory. Reuses unchanged sources/manifests to preserve Cargo
/// freshness. Returns only for a passing summary; exits 1 for failures or no applicable cases.
///
/// # Failures
///
/// Emit/build/run process errors and unreadable fixtures become case failures. Workspace, member,
/// manifest, executable, and receipt write failures terminate with `CANT_CREATE`. Missing result
/// rows terminate with `SOFTWARE`. A panic in a scoped run worker propagates to the calling thread.
pub(super) fn execute(
    cases: &[Case],
    suite_root: &Path,
    runtime: &Path,
    release: bool,
    faber: &Path,
    library_home: Option<&Path>,
    discover_ms: f64,
    started: Instant,
) {
    let workspace = super::suite_workspace(suite_root).join("rust");
    fs::create_dir_all(&workspace).unwrap_or_else(|error| {
        super::fail_cant_create(&format!("cannot create Rust workspace: {error}"))
    });
    let mut rows = vec![None; cases.len()];
    let mut jobs = Vec::new();
    let mut members = Vec::new();

    for (index, case) in cases.iter().enumerate() {
        let case_started = Instant::now();
        if matches!(case.target.outcome, Outcome::NotApplicable) {
            rows[index] = Some(json!({
                "schema": 1, "type": "case", "case": case.id, "target": "rust",
                "status": "not-applicable", "reason": case.target.reason,
                "timing_ms": {"total": ms(case_started)}
            }));
            continue;
        }

        let mut argv = vec![
            faber.display().to_string(),
            "emit".to_owned(),
            "-t".to_owned(),
            "rust".to_owned(),
            case.input.display().to_string(),
        ];
        super::append_library_home_args(&mut argv, library_home);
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
                rows[index] = Some(case_result(
                    case,
                    "fail",
                    Some(error.describe("Rust emit")),
                    "emit",
                    None,
                    &argv,
                    emit_ms,
                    0.0,
                    0.0,
                    case_started,
                ));
                continue;
            }
        };

        // A header `diagnostics` oracle judges any refusal that carries its
        // tokens, whichever phase produced it, before the pin's own phase is
        // consulted — on this lane that refusal fires in the emit child, the
        // same child the external lanes judge, so the shared rejects stay
        // comparable with the external executor.
        if let Some((status, reason, refusal)) = super::judge_reject_tokens(case, &emitted) {
            let mut row = case_result(
                case,
                status,
                reason,
                "emit",
                emitted.status.code(),
                &argv,
                emit_ms,
                0.0,
                0.0,
                case_started,
            );
            super::stamp_refusal(&mut row, refusal);
            rows[index] = Some(row);
            continue;
        }

        if case.target.phase.as_deref() == Some("emit") {
            let (status, reason, refusal) = judge_emit(case, &emitted);
            let mut row = case_result(
                case,
                status,
                reason,
                "emit",
                emitted.status.code(),
                &argv,
                emit_ms,
                0.0,
                0.0,
                case_started,
            );
            super::stamp_refusal(&mut row, refusal);
            rows[index] = Some(row);
            continue;
        }
        if !emitted.status.success() {
            let diagnostics = format!(
                "{}{}",
                String::from_utf8_lossy(&emitted.stderr),
                String::from_utf8_lossy(&emitted.stdout)
            );
            let (status, reason, refusal) = super::judge_compile_failure(case, &diagnostics);
            let mut row = case_result(
                case,
                status,
                reason,
                "emit",
                emitted.status.code(),
                &argv,
                emit_ms,
                0.0,
                0.0,
                case_started,
            );
            super::stamp_refusal(&mut row, refusal);
            rows[index] = Some(row);
            continue;
        }

        let name = format!("corpus_case_{index:04}");
        let member = workspace.join(&name);
        let source = member.join("src/main.rs");
        let manifest = member.join("Cargo.toml");
        let runtime_value = toml::Value::String(runtime.display().to_string());
        let mut code = String::from_utf8_lossy(&emitted.stdout).into_owned();
        // Corpus sources are often library-shaped with no entry point; an
        // empty main lets the member still link and run so the case's
        // run-phase expectations apply unchanged.
        if !code.contains("fn main()") {
            code.push_str("\n\nfn main() {}\n");
        }
        if code.contains("faber::") {
            code = code.replacen(
                "fn main() {",
                "fn main() {\n    crate::__faber_corpus_host::install();",
                1,
            );
            code.push_str(RAW_CORPUS_HOST_DISPATCH);
        }
        let modules = if case.input.is_file() {
            let raw_source = match fs::read_to_string(&case.input) {
                Ok(source) => source,
                Err(error) => {
                    rows[index] = Some(case_result(
                        case,
                        "fail",
                        Some(format!(
                            "cannot read Faber source for sibling modules: {error}"
                        )),
                        "emit",
                        None,
                        &argv,
                        emit_ms,
                        0.0,
                        0.0,
                        case_started,
                    ));
                    continue;
                }
            };
            match super::sibling::stage_rust_modules(
                library_home,
                faber,
                &case.input,
                &raw_source,
                &code,
                &case.dir,
                case.setup_timeout(),
                false,
            ) {
                Ok(modules) => modules,
                Err(error) => {
                    rows[index] = Some(case_result(
                        case,
                        "fail",
                        Some(error),
                        "emit",
                        None,
                        &argv,
                        emit_ms,
                        0.0,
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
        // The runtime's optional surfaces are opt-in Cargo features, and the
        // emitted code names exactly the ones it uses, so the manifest's
        // feature list is derived from the code rather than fixed per suite.
        let mut features = Vec::new();
        if code.contains("faber::Regex") {
            features.push("\"regex\"");
        }
        let needs_tokio = code.contains("tokio::") || code.contains("block_on_tokio");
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
            .ok_or_else(|| io::Error::other("source has no parent directory"))
            .and_then(fs::create_dir_all)
            .and_then(|()| write_if_changed(&source, code.as_bytes()))
            .and_then(|()| write_if_changed(&manifest, manifest_text.as_bytes()))
            .and_then(|()| {
                let parent = source
                    .parent()
                    .ok_or_else(|| io::Error::other("source has no parent directory"))?;
                for module in &modules {
                    write_if_changed(
                        &parent.join(format!("{}.rs", module.name)),
                        module.code.as_bytes(),
                    )?;
                }
                Ok(())
            });
        if let Err(error) = written {
            super::fail_cant_create(&format!("cannot prepare Rust member: {error}"));
        }
        members.push(name.clone());
        jobs.push(Job {
            index,
            case,
            name,
            emit_ms,
            started: case_started,
        });
    }

    let mut build_ms = 0.0;
    let mut build_exit = None;
    let mut build_command = None;
    let mut build_messages = BuildMessages::default();
    let mut build_error = None;
    let mut unbuilt_cases = Vec::new();
    if !members.is_empty() {
        let members_text = members
            .iter()
            .map(|name| format!("    \"{name}\","))
            .collect::<Vec<_>>()
            .join("\n");
        let root_manifest = workspace.join("Cargo.toml");
        write_if_changed(
            &root_manifest,
            format!("[workspace]\nresolver = \"2\"\nmembers = [\n{members_text}\n]\n").as_bytes(),
        )
        .unwrap_or_else(|error| {
            super::fail_cant_create(&format!("cannot write Rust workspace manifest: {error}"))
        });
        let jobs = cargo_jobs();
        let mut argv = vec![
            "cargo".to_owned(),
            "build".to_owned(),
            "--workspace".to_owned(),
            "--keep-going".to_owned(),
            "--jobs".to_owned(),
            jobs.to_string(),
            "--message-format=json".to_owned(),
            "--manifest-path".to_owned(),
            root_manifest.display().to_string(),
        ];
        if release {
            argv.push("--release".to_owned());
        }
        let building = Instant::now();
        let output = run_bounded(
            Command::new("cargo")
                .args(&argv[1..])
                .current_dir(&workspace),
            Stdio::null(),
            RUST_BUILD_TIMEOUT,
        );
        build_ms = ms(building);
        build_command = Some(json!({"argv": argv, "cwd": workspace}));
        match output {
            Ok(output) => {
                build_exit = output.status.code();
                build_messages = parse_cargo_messages(&output.stdout);
                // Cargo's human stderr duplicates the JSON errors; forward it
                // so the failure is visible in logs while stdout stays a pure
                // JSON-lines stream.
                if !output.status.success() {
                    eprint!("{}", String::from_utf8_lossy(&output.stderr));
                }
            }
            Err(error) => {
                if error.is_timeout() {
                    if let Some(output) = error.partial_output() {
                        eprint!("{}", String::from_utf8_lossy(&output.stderr));
                    }
                    println!(
                        "{}",
                        build_timeout_report(building.elapsed(), RUST_BUILD_TIMEOUT, cases.len())
                    );
                    std::process::exit(1);
                }
                if let Some(output) = error.partial_output() {
                    build_messages = parse_cargo_messages(&output.stdout);
                    eprint!("{}", String::from_utf8_lossy(&output.stderr));
                }
                build_error = Some(error.describe("Cargo build"));
            }
        }
    }

    let mut run_jobs = Vec::new();
    for job in jobs {
        // Cases already resolved above — not-applicable, emit failures, emit
        // pins — never joined the batch and keep the row they recorded.
        if rows[job.index].is_some() {
            continue;
        }
        let diagnostic = build_messages
            .errors
            .iter()
            .filter(|(name, _)| name == &job.name)
            .map(|(_, rendered)| rendered.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        // Only the current message stream can authorize a binary: files from an earlier selection
        // survive on disk. Cargo's reported executable path is authoritative; it may be outside the
        // workspace when CARGO_TARGET_DIR relocates the build output.
        let artifact = current_artifact(&build_messages, &job.name);
        let artifact = match artifact {
            // Cargo emits a compiler-artifact record only after that member's
            // executable is complete. A partial message stream after a timeout
            // can therefore still prove which cases finished building.
            Some(artifact) => artifact,
            _ => {
                let reason = match &build_error {
                    Some(error) => format!(
                        "{error}; Cargo produced no current artifact for {}",
                        job.case.id
                    ),
                    None => format!(
                        "Cargo produced no current artifact for {}; {diagnostic}",
                        job.case.id
                    ),
                };
                unbuilt_cases.push(job.case.id.clone());
                rows[job.index] = Some(case_result(
                    job.case,
                    "fail",
                    Some(reason),
                    "build",
                    build_exit,
                    &[],
                    job.emit_ms,
                    0.0,
                    0.0,
                    job.started,
                ));
                continue;
            }
        };
        let stable = stable_binary_path(&workspace, &job.name);
        let caching = Instant::now();
        let cache_state = match stable_executable(&artifact.executable, &stable, artifact.fresh) {
            Ok(state) => state,
            Err(error) => {
                super::fail_cant_create(&format!("cannot prepare stable Rust executable: {error}"));
            }
        };
        let cache_ms = ms(caching);
        run_jobs.push(RunJob {
            index: job.index,
            case: job.case,
            binary: stable,
            emit_ms: job.emit_ms,
            started: job.started,
            cache_state,
            cache_ms,
            cargo_fresh: artifact.fresh,
        });
    }
    run_ready_cases(&run_jobs, &mut rows);

    let mut passed = 0;
    let mut refusals = super::RefusalTally::default();
    let mut not_applicable = 0;
    let mut failed = 0;
    let mut reused = 0;
    let mut compared = 0;
    let mut installed = 0;
    for (index, row) in rows.into_iter().enumerate() {
        let Some(mut row) = row else {
            super::fail_software(&format!(
                "no result recorded for Rust case {}",
                cases[index].id
            ))
        };
        row["fingerprint"] = json!(cases[index].fingerprint());
        if row["status"] != "not-applicable" {
            // Every judged row carries the emit command that produced its
            // member, so a failing case can be reproduced by hand from the
            // log alone.
            row["emit_command"] = json!({
                "argv": [faber.display().to_string(), "emit".to_owned(), "-t".to_owned(),
                    "rust".to_owned(), cases[index].input.display().to_string()],
                "cwd": cases[index].dir
            });
        }
        match row["status"].as_str() {
            Some("pass") => passed += 1,
            Some("refused") => refusals.record(&mut row),
            Some("not-applicable") => not_applicable += 1,
            _ => failed += 1,
        }
        match row["artifact"]["state"].as_str() {
            Some("reused") => reused += 1,
            Some("identical") => compared += 1,
            Some("installed" | "updated") => installed += 1,
            _ => {}
        }
        println!("{row}");
    }
    let refused = refusals.total();
    let status = summary_status(passed, refused, failed);
    println!(
        "{}",
        json!({
            "schema": 1, "type": "summary", "target": "rust", "cases": cases.len(),
            "passed": passed, "refused": refused,
            "refused_designed": refusals.designed(), "refused_not_yet": refusals.not_yet(),
            "refused_never": refusals.never(),
            "not_applicable": not_applicable, "failed": failed, "status": status,
            "build": {"command": build_command, "exit": build_exit,
                "cargo_invocations": usize::from(!members.is_empty()),
                "finished": build_messages.finished.is_some(),
                "timed_out": false, "unbuilt_cases": unbuilt_cases},
            "executables": {"reused": reused, "identical": compared, "installed_or_updated": installed},
            "timing_ms": {"discover": discover_ms, "build": build_ms, "total": ms(started)}
        })
    );
}

/// Run already-built case binaries concurrently, filling rows by original case index.
///
/// Jobs must have distinct indices within `rows`, each naming a published executable. Cargo has
/// finished before this starts; exclusive workspace ownership must prevent another invocation
/// from republishing a binary during execution. Each case retains its own cwd, stdin, and timeout.
/// Worker completion order cannot reorder the report; only the caller prints the indexed rows.
/// Scoped-thread panics propagate, rather than being represented as ordinary failing case rows.
fn run_ready_cases(jobs: &[RunJob<'_>], rows: &mut [Option<Value>]) {
    if jobs.is_empty() {
        return;
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(MAX_CONCURRENT_RUNS)
        .min(jobs.len());
    let next = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let sender = sender.clone();
            let next = &next;
            let jobs = &jobs;
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(index) else {
                        break;
                    };
                    let (status, reason, refusal, exit, run_ms, compare_ms) =
                        run_binary(job.case, &job.binary);
                    let mut argv = vec![job.binary.display().to_string()];
                    argv.extend(job.case.args.iter().cloned());
                    let mut row = case_result(
                        job.case,
                        status,
                        reason,
                        "run",
                        exit,
                        &argv,
                        job.emit_ms,
                        run_ms,
                        compare_ms,
                        job.started,
                    );
                    super::stamp_refusal(&mut row, refusal);
                    row["artifact"] = json!({
                        "state": job.cache_state,
                        "cargo_fresh": job.cargo_fresh
                    });
                    row["timing_ms"]["cache"] = json!(job.cache_ms);
                    sender.send((job.index, row)).ok();
                }
            });
        }
        drop(sender);
        for (index, row) in receiver {
            rows[index] = Some(row);
        }
    });
}

/// Judge emission without any per-target outcome lookup.
fn judge_emit(case: &Case, output: &Output) -> super::Verdict {
    super::external::judge_phase(case, "emit", output)
}

/// Run one member's stable executable with the case's args and stdin and
/// compare the output.
///
/// Known-fails go through `judge_binary_output`; passing cases compare
/// the exit against the expectation (`exit`, or any nonzero when
/// `exit_nonzero`), the stdout golden after newline normalization, the
/// stderr golden byte for byte for clean exits, and the `stdout_contains`/
/// `stderr_contains` fragments. A nonzero expected exit uses target-specific
/// `stderr_contains` instead of comparing the source's runner stderr golden.
/// Returns the status, reason, exit code and the run/compare timings for the row; a stdin fixture
/// or golden that cannot be read fails the case rather than the lane.
///
/// No stdin fixture means an immediately closed input stream. Process start/poll/timeout failure
/// returns no exit code and zero compare time. Other `None` exit codes represent statuses without
/// a numeric code; all timings are milliseconds. Comparison stops at the first failing check.
pub(super) fn run_binary(
    case: &Case,
    binary: &Path,
) -> (
    &'static str,
    Option<String>,
    Option<super::RefusalClass>,
    Option<i32>,
    f64,
    f64,
) {
    let stdin = match stdin_stream(case.stdin.as_ref()) {
        Ok(stream) => stream,
        Err(error) => {
            return (
                "fail",
                Some(format!("cannot read stdin fixture: {error}")),
                None,
                None,
                0.0,
                0.0,
            );
        }
    };
    let file_output = match super::FileOutputs::prepare(case) {
        Ok(outputs) => outputs,
        Err(reason) => return ("fail", Some(reason), None, None, 0.0, 0.0),
    };
    let running = Instant::now();
    let output = run_bounded(
        Command::new(binary)
            .args(file_output.args(case))
            .current_dir(&case.dir),
        stdin,
        case.timeout,
    );
    let run_ms = ms(running);
    let output = match output {
        Ok(output) => output,
        Err(error) => {
            let (status, reason) = if error.is_timeout() {
                super::judge_run_timeout(case, error.describe("Rust binary"))
            } else {
                ("fail", Some(error.describe("Rust binary")))
            };
            return (status, reason, None, None, run_ms, 0.0);
        }
    };
    let comparing = Instant::now();
    let (status, reason, refusal) = if matches!(case.target.outcome, Outcome::Rejects) {
        judge_binary_output(case, &output)
    } else {
        let expected = match case.expected() {
            Ok(expected) => expected,
            Err(reason) => {
                return (
                    "fail",
                    Some(reason),
                    None,
                    output.status.code(),
                    run_ms,
                    ms(comparing),
                );
            }
        };
        let stdout = expected.stdout.as_ref().map(Fixture::read);
        let stderr = expected.stderr.as_ref().map(Fixture::read);
        match (stdout, stderr) {
            _ if !super::exit_matches(expected, &output.status) => (
                "fail",
                Some(format!(
                    "exit mismatch: {}",
                    super::render_exit_mismatch(expected, &output.status)
                )),
                None,
            ),
            (Some(stdout), _) if !stdout.stdout_matches(&output.stdout) => {
                ("fail", stdout.stdout_mismatch(&output.stdout), None)
            }
            (_, Some(stderr))
                if expected.expects_clean_exit() && !stderr.stderr_matches(&output.stderr) =>
            {
                ("fail", stderr.stderr_mismatch(&output.stderr), None)
            }
            _ if expected.stdout_contains.as_ref().is_some_and(|fragment| {
                !String::from_utf8_lossy(&output.stdout).contains(fragment)
            }) =>
            {
                ("fail", Some("stdout diagnostic mismatch".to_owned()), None)
            }
            _ if expected
                .stderr_contains
                .iter()
                .any(|fragment| !String::from_utf8_lossy(&output.stderr).contains(fragment)) =>
            {
                ("fail", Some("stderr diagnostic mismatch".to_owned()), None)
            }
            _ => ("pass", None, None),
        }
    };
    let (status, reason) = file_output.judge(case, status, reason);
    (
        status,
        reason,
        refusal,
        output.status.code(),
        run_ms,
        ms(comparing),
    )
}

/// Compare the executable against the case-owned oracle.
fn judge_binary_output(case: &Case, output: &Output) -> super::Verdict {
    if let Some(judged) = super::judge_reject_tokens(case, output) {
        return judged;
    }
    let (status, reason) = super::external::judge_run_output(case, output);
    (status, reason, None)
}

/// Distill a `cargo build --message-format=json` stream into what judging
/// needs: `compiler-artifact` lines for bin targets record the executable
/// path and fresh flag by member name (the last line for a member wins);
/// `compiler-message` lines at error level record the rendered diagnostic by
/// member; the `build-finished` line records the success flag. Lines that are
/// not valid JSON objects are skipped — the stream belongs to Cargo, and a
/// stray line must not break the lane. Missing/unrecognized fields are ignored and invalid UTF-8
/// is decoded lossily. This is transport parsing, not artifact admission: `execute` separately
/// checks the expected executable path and file presence before using a recorded artifact.
fn parse_cargo_messages(stdout: &[u8]) -> BuildMessages {
    let mut messages = BuildMessages::default();
    for line in String::from_utf8_lossy(stdout).lines() {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        match value["reason"].as_str() {
            Some("compiler-artifact") => {
                let Some(name) = value["target"]["name"].as_str() else {
                    continue;
                };
                let Some(executable) = value["executable"].as_str() else {
                    continue;
                };
                if !value["target"]["kind"]
                    .as_array()
                    .is_some_and(|kinds| kinds.iter().any(|kind| kind == "bin"))
                {
                    continue;
                }
                messages.artifacts.insert(
                    name.to_owned(),
                    CargoArtifact {
                        executable: PathBuf::from(executable),
                        fresh: value["fresh"] == true,
                    },
                );
            }
            Some("compiler-message") if value["message"]["level"] == "error" => {
                if let (Some(name), Some(rendered)) = (
                    value["target"]["name"].as_str(),
                    value["message"]["rendered"].as_str(),
                ) {
                    messages.errors.push((name.to_owned(), rendered.to_owned()));
                }
            }
            Some("build-finished") => messages.finished = value["success"].as_bool(),
            _ => {}
        }
    }
    messages
}

/// Admit a member's executable only when the current Cargo message stream reported it and the
/// reported file exists. Do not reconstruct its location: Cargo may honor `CARGO_TARGET_DIR` or
/// another supported target layout, and the message identifies the artifact Cargo built.
fn current_artifact<'a>(messages: &'a BuildMessages, member: &str) -> Option<&'a CargoArtifact> {
    messages
        .artifacts
        .get(member)
        .filter(|artifact| artifact.executable.is_file())
}

/// The lane-owned copy a case executes from: `<workspace>/executables/<name>`
/// (see `stable_executable`).
fn stable_binary_path(workspace: &Path, name: &str) -> PathBuf {
    workspace
        .join("executables")
        .join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

/// Write `contents` to `path` unless the file already holds them. A rerun
/// over an existing workspace then leaves unchanged members untouched, so
/// Cargo can keep considering them fresh. Parents must already exist; unreadable existing files
/// fail rather than being overwritten. Replacements use an ordinary write, not an atomic rename.
fn write_if_changed(path: &Path, contents: &[u8]) -> io::Result<()> {
    match fs::read(path) {
        Ok(existing) if existing == contents => Ok(()),
        Ok(_) => fs::write(path, contents),
        Err(error) if error.kind() == io::ErrorKind::NotFound => fs::write(path, contents),
        Err(error) => Err(error),
    }
}

/// Read a file's size and mtime as a `FileStamp`, following symlinks.
/// Metadata/time failures, pre-epoch mtimes, and nanosecond counts exceeding `u64` return I/O
/// errors for the caller to classify; the stamp is not a regular-file or content-identity check.
fn file_stamp(path: &Path) -> io::Result<FileStamp> {
    let metadata = fs::metadata(path)?;
    let modified = metadata
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?;
    let modified_ns = modified.as_nanos().try_into().map_err(io::Error::other)?;
    Ok(FileStamp {
        size: metadata.len(),
        modified_ns,
    })
}

/// Byte-compare two files already known to share `size`, reading both in
/// lockstep through fixed buffers so a large binary never loads whole.
/// The caller must prevent concurrent writes: exactly `size` bytes are compared, short reads
/// return an error, and any bytes beyond that size are not examined.
fn same_contents(left: &Path, right: &Path, size: u64) -> io::Result<bool> {
    let mut left = fs::File::open(left)?;
    let mut right = fs::File::open(right)?;
    let mut left_buf = [0_u8; 65_536];
    let mut right_buf = [0_u8; 65_536];
    let mut remaining = size;
    while remaining != 0 {
        let count =
            usize::try_from(remaining.min(left_buf.len() as u64)).map_err(io::Error::other)?;
        left.read_exact(&mut left_buf[..count])?;
        right.read_exact(&mut right_buf[..count])?;
        if left_buf[..count] != right_buf[..count] {
            return Ok(false);
        }
        remaining -= count as u64;
    }
    Ok(true)
}

/// Publish a built candidate as the stable executable a case will run, and
/// report what happened:
///
/// * `reused` — Cargo says the member was fresh and both stamps match the receipt; under the
///   exclusive-ownership assumption no bytes need to be compared or copied;
/// * `identical` — candidate bytes match the existing stable copy; the receipt is refreshed and
///   the stable file keeps its inode;
/// * `installed` / `updated` — the bytes changed (or no stable file existed);
///   the candidate is copied through a temp file and renamed into place, so a
///   reader never observes a partial binary.
///
/// `candidate` must be a completed, distinct Cargo binary, and `stable` an executor-owned path.
/// No other publisher or writer may use these paths concurrently; size/mtime receipts are not
/// protection against arbitrary external edits. Creates the stable parent directory as needed.
///
/// # Errors
///
/// Returns I/O errors for executable metadata/read/copy/rename or receipt serialization/write
/// failures. A receipt failure after publication can leave the new binary installed even though
/// this call returns an error. Temp files are removed after rename failure on a best-effort basis.
fn stable_executable(candidate: &Path, stable: &Path, fresh: bool) -> io::Result<&'static str> {
    let dir = stable
        .parent()
        .ok_or_else(|| io::Error::other("stable executable path has no parent"))?;
    fs::create_dir_all(dir)?;
    let candidate_stamp = file_stamp(candidate)?;
    let stable_stamp = match file_stamp(stable) {
        Ok(stamp) => Some(stamp),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let receipt_path = stable.with_extension("receipt.json");
    let receipt = fs::read(&receipt_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<StableReceipt>(&bytes).ok());
    if fresh
        && stable_stamp.as_ref().is_some_and(|stamp| {
            receipt.as_ref().is_some_and(|receipt| {
                receipt.candidate == candidate_stamp && receipt.stable == *stamp
            })
        })
    {
        return Ok("reused");
    }
    if let Some(stamp) = &stable_stamp
        && stamp.size == candidate_stamp.size
        && same_contents(candidate, stable, candidate_stamp.size)?
    {
        write_stable_receipt(&receipt_path, &candidate_stamp, stamp)?;
        return Ok("identical");
    }
    let name = stable
        .file_name()
        .ok_or_else(|| io::Error::other("stable executable path has no file name"))?;
    let temp = dir.join(format!(
        ".{}.{}.tmp",
        name.to_string_lossy(),
        std::process::id()
    ));
    fs::copy(candidate, &temp)?;
    if let Err(error) = fs::rename(&temp, stable) {
        fs::remove_file(&temp).ok();
        return Err(error);
    }
    write_stable_receipt(&receipt_path, &candidate_stamp, &file_stamp(stable)?)?;
    Ok(if stable_stamp.is_some() {
        "updated"
    } else {
        "installed"
    })
}

/// Atomically replace the receipt beside a stable executable, through a temp
/// file. A crash between the executable's rename and this write leaves a
/// stale receipt, whose worst effect is one unnecessary byte comparison on
/// the next run. The caller must serialize publication to this path; the PID-suffixed temp name
/// separates processes, not simultaneous writes from threads in the same process. Serialization,
/// write, and rename failures are returned; failed-renaming cleanup is best effort.
fn write_stable_receipt(path: &Path, candidate: &FileStamp, stable: &FileStamp) -> io::Result<()> {
    let receipt = StableReceipt {
        candidate: *candidate,
        stable: *stable,
    };
    let bytes = serde_json::to_vec(&receipt).map_err(io::Error::other)?;
    let temp = path.with_extension(format!("receipt.{}.tmp", std::process::id()));
    fs::write(&temp, bytes)?;
    if let Err(error) = fs::rename(&temp, path) {
        fs::remove_file(&temp).ok();
        return Err(error);
    }
    Ok(())
}

/// One case row for the lane's JSON-lines stream, with the timings each
/// phase contributed. An empty `argv` records no command: the phase ran
/// inside this process or in the batched build, whose command the summary
/// already carries. `reason == None` serializes as `null` for a verdict needing no explanation;
/// `exit == None` means no numeric child exit is available (not run, failed to start, or signaled).
/// Durations are milliseconds and total time includes waiting for the shared batch and run pool.
/// This constructs a row only; command reproduction metadata and final status relabeling are
/// attached later by `execute`.
#[allow(clippy::too_many_arguments)]
fn case_result(
    case: &Case,
    status: &str,
    reason: Option<String>,
    phase: &str,
    exit: Option<i32>,
    argv: &[String],
    emit_ms: f64,
    run_ms: f64,
    compare_ms: f64,
    started: Instant,
) -> Value {
    json!({
        "schema": 1, "type": "case", "case": case.id, "target": "rust",
        "status": status, "reason": reason, "phase": phase, "exit": exit,
        "command": if argv.is_empty() { Value::Null } else { json!({"argv": argv, "cwd": case.dir}) },
        "timing_ms": {"emit": emit_ms, "run": run_ms, "compare": compare_ms, "total": ms(started)}
    })
}
