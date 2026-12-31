//! CLI entrypoints for `faber corpus --mesh` and `faber corpus worker`.
//!
//! Resolves manifests, targets (`all` expands to all known check targets), TLS 1.3 / mTLS
//! options, and WebSocket upgrade headers without reading any `FABER_*` or `RADIX_*` env vars.

use super::check_apple::{MetalChecker, SwiftChecker};
use super::check_extended::ExtendedLanguageChecker;
use super::check_gpu_ir::GpuIrChecker;
use super::check_rust::{RuntimeCacheSpec, RustChecker};
use super::coordinator::{self, COORD_NODE_ID, CoordinatorConfig};
use super::coordinator_spawn::{ExternalWorkerPaths, LocalSpawnConfig, discover_repo_root};
use super::judge::TargetSummary;
use super::protocol::Tier;
use super::run_exec::{DEFAULT_RUN_TARGETS, RunChecker, RunRuntimeConfig};
use super::target_worker::{self, TargetChecker, TlsOptions, WorkerConnectConfig};
use crate::cli::{CorpusRunArgs, CorpusWorkerArgs};
use crate::commands::corpus::manifest;
use crate::commands::corpus::selection::Selectors;
use crate::commands::corpus::{
    ResolvedCorpusInput, fail_config, fail_usage, resolve_corpus_run_input,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const DEFAULT_MAX_LOCAL_WORKERS: usize = 8;
const DEFAULT_MAX_INFLIGHT_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_RECONNECT_ATTEMPTS: u32 = 5;

/// Full default set of check-tier targets expanded for omitted `--targets` or `--targets all`.
pub(crate) const DEFAULT_MESH_TARGETS: &[&str] = &[
    "mir",
    "fhir",
    "hir",
    "lir",
    "kir",
    "air",
    "roundtrip",
    "clif-jit",
    "clif",
    "isa",
    "wasm",
    "wasm32",
    "basic",
    "evm",
    "rust",
    "swift",
    "metal",
    "llvm",
    "wgsl",
    "cuda",
    "amd",
    "stablehlo",
    "fortran",
    "haskell",
    "odin",
    "pascal",
    "cobol",
    "sexp",
    "c",
    "go",
    "ts",
    "python",
];

static SIGNAL_CANCEL: AtomicBool = AtomicBool::new(false);

/// Expand `--targets` (defaulting to [`DEFAULT_MESH_TARGETS`] when empty or containing `all`).
#[must_use]
pub(crate) fn expand_targets(raw: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let push_all = |seen: &mut BTreeSet<String>, out: &mut Vec<String>| {
        for &t in DEFAULT_MESH_TARGETS {
            if seen.insert(t.to_owned()) {
                out.push(t.to_owned());
            }
        }
    };
    if raw.is_empty() {
        push_all(&mut seen, &mut out);
        return out;
    }
    for entry in raw {
        let t = entry.trim();
        if t == "all" {
            push_all(&mut seen, &mut out);
        } else if !t.is_empty() && seen.insert(t.to_owned()) {
            out.push(t.to_owned());
        }
    }
    out
}

/// Parse repeatable `--ws-header KEY=VALUE` flags.
///
/// # Errors
///
/// Returns an error if any entry omits `=` or has an empty header name.
pub(crate) fn parse_ws_headers(raw: &[String]) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for entry in raw {
        let (key, val) = entry
            .split_once('=')
            .ok_or_else(|| format!("invalid --ws-header `{entry}` (expected KEY=VALUE)"))?;
        let key = key.trim();
        if key.is_empty() {
            return Err(format!("invalid --ws-header `{entry}` (empty header name)"));
        }
        map.insert(key.to_owned(), val.trim().to_owned());
    }
    Ok(map)
}

/// Build optional [`TlsOptions`] from CLI flags, validating cert/key pairing.
///
/// # Errors
///
/// Returns an error if only one of `--tls-cert` / `--tls-key` is supplied.
pub(crate) fn build_tls_options(
    ca: Option<&Path>,
    cert: Option<&Path>,
    key: Option<&Path>,
    server_name: Option<&str>,
    pinned_peers: &[String],
) -> Result<Option<TlsOptions>, String> {
    if ca.is_none()
        && cert.is_none()
        && key.is_none()
        && server_name.is_none()
        && pinned_peers.is_empty()
    {
        return Ok(None);
    }
    if cert.is_some() != key.is_some() {
        return Err("--tls-cert and --tls-key must be supplied together".to_owned());
    }
    Ok(Some(TlsOptions {
        cert: cert.map(|p| p.to_string_lossy().into_owned()),
        key: key.map(|p| p.to_string_lossy().into_owned()),
        ca: ca.map(|p| p.to_string_lossy().into_owned()),
        server_name: server_name.map(str::to_owned),
        pinned_peers: pinned_peers.to_vec(),
    }))
}

/// Validate mutual-exclusion and range rules for `faber corpus --mesh`.
///
/// # Errors
///
/// Returns a usage error string if incompatible flags or invalid values are present.
pub(crate) fn validate_mesh_args(args: &CorpusRunArgs) -> Result<(), String> {
    if args.unified {
        return Err("--mesh cannot be combined with --unified".to_owned());
    }
    if args.mesh_workers == Some(0) {
        return Err("--mesh-workers must be at least 1".to_owned());
    }
    Tier::parse(&args.tier).map_err(|err| format!("invalid --tier: {err}"))?;
    parse_ws_headers(&args.ws_headers)?;
    build_tls_options(
        args.tls_ca.as_deref(),
        args.tls_cert.as_deref(),
        args.tls_key.as_deref(),
        args.tls_server_name.as_deref(),
        &args.tls_pinned_peers,
    )?;
    Ok(())
}

/// Execute `faber corpus --mesh ...`.
pub(crate) fn execute_mesh(args: &CorpusRunArgs) {
    if let Err(msg) = validate_mesh_args(args) {
        fail_usage(&msg);
    }
    let tier = Tier::parse(&args.tier).unwrap_or_else(|err| fail_usage(&err.to_string()));
    let targets = if tier == Tier::Run {
        expand_run_targets(&args.targets)
    } else {
        expand_targets(&args.targets)
    };
    if targets.is_empty() {
        fail_usage("--targets produced an empty target list");
    }
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest_set = resolve_manifest_set(args, &target_refs);
    let tls = build_tls_options(
        args.tls_ca.as_deref(),
        args.tls_cert.as_deref(),
        args.tls_key.as_deref(),
        args.tls_server_name.as_deref(),
        &args.tls_pinned_peers,
    )
    .unwrap_or_else(|err| fail_usage(&err));
    let ws_headers = parse_ws_headers(&args.ws_headers).unwrap_or_else(|err| fail_usage(&err));
    let compile_workers = args.mesh_workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, DEFAULT_MAX_LOCAL_WORKERS)
    });

    let mut cfg = CoordinatorConfig::new(tier, targets.clone(), compile_workers);
    cfg.listen.clone_from(&args.listen);
    cfg.tls = tls;
    cfg.ws_headers = ws_headers;
    cfg.wait_workers = Duration::from_millis(args.wait_workers_ms);
    cfg.out_dir.clone_from(&args.out_dir);
    if !args.no_local_workers {
        cfg.local_spawn = Some(LocalSpawnConfig {
            targets,
            tier,
            compile_workers,
            library_home: args.library.library_home.clone(),
            cache_dir: args.cache_dir.clone(),
            external: ExternalWorkerPaths {
                c_go: args.c_go_worker.clone(),
                ts: args.ts_worker.clone(),
                python: args.python_worker.clone(),
            },
        });
    }

    let cancel = install_signal_cancel();
    let started = Instant::now();
    let stdout = io::stdout();
    let result = coordinator::run_coordinator(manifest_set.cases, cfg, stdout.lock(), Some(cancel))
        .unwrap_or_else(|err| fail_config(&err));
    print_mesh_summary(&result, started.elapsed());
    let exit_code = exit_code_for_summaries(&result.summaries);
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
}

/// Process exit status matching `unified::exit_code_for_summary`: nonzero when any target failed.
#[must_use]
pub(crate) fn exit_code_for_summaries(summaries: &[TargetSummary]) -> i32 {
    if summaries.iter().any(|s| s.failed > 0) {
        faber_cli::exit_status::FAILURE
    } else {
        0
    }
}

/// Execute `faber corpus worker ...`.
pub(crate) fn execute_worker(args: &CorpusWorkerArgs) {
    let tier = Tier::parse(&args.tier).unwrap_or_else(|err| fail_usage(&err.to_string()));
    if args.slots == 0 {
        fail_usage("--slots must be at least 1");
    }
    let tls = build_tls_options(
        args.tls_ca.as_deref(),
        args.tls_cert.as_deref(),
        args.tls_key.as_deref(),
        args.tls_server_name.as_deref(),
        &args.tls_pinned_peers,
    )
    .unwrap_or_else(|err| fail_usage(&err));
    let ws_headers = parse_ws_headers(&args.ws_headers).unwrap_or_else(|err| fail_usage(&err));
    let targets = if tier == Tier::Run {
        expand_run_targets(&args.targets)
    } else {
        expand_targets(&args.targets)
    };
    if targets.is_empty() {
        fail_usage("--targets must specify at least one target");
    }
    let checkers = build_checkers(&targets, tier, args.cache_dir.as_deref())
        .unwrap_or_else(|err| fail_usage(&err));
    let pid = std::process::id();
    let temp_dir = tempfile::TempDir::new()
        .unwrap_or_else(|err| fail_config(&format!("create worker socket dir: {err}")));
    let cfg = WorkerConnectConfig {
        worker_id: args
            .worker_id
            .clone()
            .unwrap_or_else(|| format!("worker-{pid}")),
        node_id: args
            .node_id
            .unwrap_or_else(|| u16::try_from(1 + (pid % 60_000)).unwrap_or(1)),
        coord_node_id: args.coord_node_id.unwrap_or(COORD_NODE_ID),
        coord_endpoint: args.connect.clone(),
        listen_endpoint: format!("unix://{}/worker.sock", temp_dir.path().display()),
        slots: args.slots,
        max_inflight_bytes: DEFAULT_MAX_INFLIGHT_BYTES,
        tls,
        ws_headers,
        max_reconnect_attempts: DEFAULT_RECONNECT_ATTEMPTS,
    };
    let stats = target_worker::run_target_worker(cfg, checkers, install_signal_cancel())
        .unwrap_or_else(|err| fail_config(&err));
    drop(writeln!(
        io::stderr(),
        "mesh worker done: targets=[{}] completed={} failed={} timed_out={} rejected={} registrations={} drain_sent={}",
        stats.advertised_targets.join(","),
        stats.jobs_completed,
        stats.jobs_failed,
        stats.jobs_timed_out,
        stats.jobs_rejected,
        stats.registrations,
        stats.drain_sent,
    ));
}

fn expand_run_targets(raw: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let push_all = |seen: &mut BTreeSet<String>, out: &mut Vec<String>| {
        for &t in DEFAULT_RUN_TARGETS {
            if seen.insert(t.to_owned()) {
                out.push(t.to_owned());
            }
        }
    };
    if raw.is_empty() {
        push_all(&mut seen, &mut out);
        return out;
    }
    for entry in raw {
        let t = entry.trim();
        if t == "all" {
            push_all(&mut seen, &mut out);
        } else if !t.is_empty() && seen.insert(t.to_owned()) {
            out.push(t.to_owned());
        }
    }
    out
}

fn build_checkers(
    targets: &[String],
    tier: Tier,
    cache_dir: Option<&Path>,
) -> Result<Vec<Box<dyn TargetChecker>>, String> {
    let repo_root = std::env::current_exe()
        .ok()
        .and_then(|e| discover_repo_root(&e));
    if tier == Tier::Run {
        let mut enabled = BTreeSet::new();
        for target in targets {
            if DEFAULT_RUN_TARGETS.contains(&target.as_str()) {
                enabled.insert(target.clone());
            } else {
                return Err(format!(
                    "unsupported built-in run worker target `{target}` (expected c, go, rust, ts, python, wasm)"
                ));
            }
        }
        let mut runtimes = repo_root
            .as_deref()
            .map_or_else(RunRuntimeConfig::default, RunRuntimeConfig::from_repo_root);
        if let (Some(dir), Some(root)) = (cache_dir, repo_root.as_deref())
            && root.join("emitters-rs/rust/runtime/rust").is_dir()
        {
            let norma_crate_dir = faber_cli::runtime_cache::provider()
                .and_then(|p| (p.rust_norma)(&dir.join("rust-norma")));
            runtimes.rust_cache = Some(RuntimeCacheSpec {
                cache_dir: dir.join("rust-runtime"),
                runtime_crate_dir: root.join("emitters-rs/rust/runtime/rust"),
                norma_crate_dir,
                features: Vec::new(),
            });
        }
        return Ok(vec![Box::new(RunChecker::probe_targets(
            &enabled, runtimes,
        ))]);
    }
    let (mut rust, mut swift, mut metal, mut gpu, mut ext) = (false, false, false, false, false);
    for target in targets {
        match target.as_str() {
            "rust" => rust = true,
            "swift" => swift = true,
            "metal" => metal = true,
            "llvm" | "wgsl" | "cuda" | "amd" | "stablehlo" => gpu = true,
            "fortran" | "haskell" | "odin" | "pascal" | "cobol" | "sexp" => ext = true,
            other => {
                return Err(format!(
                    "unsupported built-in worker target `{other}` (expected rust, swift, metal, llvm, wgsl, cuda, amd, stablehlo, fortran, haskell, odin, pascal, cobol, sexp)"
                ));
            }
        }
    }
    let mut checkers: Vec<Box<dyn TargetChecker>> = Vec::new();
    if rust {
        let c = match (cache_dir, repo_root.as_deref()) {
            (Some(dir), Some(root)) if root.join("emitters-rs/rust/runtime/rust").is_dir() => {
                let norma_crate_dir = faber_cli::runtime_cache::provider()
                    .and_then(|p| (p.rust_norma)(&dir.join("rust-norma")));
                RustChecker::with_runtime_cache(RuntimeCacheSpec {
                    cache_dir: dir.join("rust-runtime"),
                    runtime_crate_dir: root.join("emitters-rs/rust/runtime/rust"),
                    norma_crate_dir,
                    features: Vec::new(),
                })
            }
            _ => RustChecker::new(None),
        };
        checkers.push(Box::new(c));
    }
    if swift {
        let c = match (cache_dir, repo_root.as_deref()) {
            (Some(dir), Some(root))
                if root
                    .join("emitters-rs/swift/runtime/Sources/FaberRuntime")
                    .is_dir() =>
            {
                SwiftChecker::with_runtime_sources(
                    &root.join("emitters-rs/swift/runtime/Sources/FaberRuntime"),
                    &dir.join("swift-runtime"),
                )?
            }
            _ => SwiftChecker::new(None),
        };
        checkers.push(Box::new(c));
    }
    if metal {
        checkers.push(Box::new(MetalChecker::new()));
    }
    if gpu {
        checkers.push(Box::new(GpuIrChecker::probe()));
    }
    if ext {
        checkers.push(Box::new(ExtendedLanguageChecker::probe()));
    }
    Ok(checkers)
}

fn resolve_manifest_set(args: &CorpusRunArgs, target_refs: &[&str]) -> manifest::CaseManifestSet {
    let has_sel = args.filter.is_some()
        || !args.domain.is_empty()
        || !args.category.is_empty()
        || !args.case.is_empty();
    let suite_selectors = || Selectors {
        domains: args.domain.clone(),
        categories: args.category.clone(),
        cases: args.case.clone(),
        filter: args.filter.clone(),
    };
    match resolve_corpus_run_input(args.input.as_deref()) {
        ResolvedCorpusInput::Path(path) if path.is_dir() && path.join("corpus.toml").is_file() => {
            manifest::load_suite_manifest(&path, target_refs, &suite_selectors())
                .unwrap_or_else(|e| e.exit())
        }
        ResolvedCorpusInput::Path(path) => {
            if has_sel {
                fail_usage("--filter/--domain/--category/--case apply only to a suite");
            }
            manifest::load_single_manifest(&path, target_refs).unwrap_or_else(|e| e.exit())
        }
        ResolvedCorpusInput::EmbeddedCase { suite_dir, case_id } => {
            if has_sel {
                fail_usage("selection flags cannot be combined with a single embedded case ID");
            }
            let sel = Selectors {
                cases: vec![case_id],
                ..Selectors::default()
            };
            manifest::load_suite_manifest(&suite_dir, target_refs, &sel)
                .unwrap_or_else(|e| e.exit())
        }
        ResolvedCorpusInput::EmbeddedAllSuites(dirs) if dirs.len() == 1 => {
            manifest::load_suite_manifest(&dirs[0], target_refs, &suite_selectors())
                .unwrap_or_else(|e| e.exit())
        }
        ResolvedCorpusInput::EmbeddedAllSuites(_) => {
            fail_usage("mesh mode requires one suite directory, single file, or embedded case ID")
        }
    }
}

fn print_mesh_summary(result: &coordinator::CoordinatorResult, elapsed: Duration) {
    let mut stderr = io::stderr();
    for s in &result.summaries {
        drop(writeln!(
            stderr,
            "mesh [{}] {}: {} cases, {} passed, {} refused ({} designed, {} not-yet, {} never), {} n/a, {} failed -> {}",
            s.tier.as_str(),
            s.target,
            s.cases,
            s.passed,
            s.refused_total(),
            s.refused_designed,
            s.refused_not_yet,
            s.refused_never,
            s.not_applicable,
            s.failed,
            s.status(),
        ));
    }
    let t = &result.telemetry;
    drop(writeln!(
        stderr,
        "mesh telemetry: elapsed_ms={} peak_active={} compile_dispatches={} target_dispatches={} cache_hits={} retries={} timeouts={} worker_losses={} respawns={} unavailable={} broken_pipe={}",
        elapsed.as_millis(),
        t.peak_active_cases,
        t.compile_dispatches,
        t.target_dispatches,
        t.cache_hits,
        t.retries,
        t.timeouts,
        t.worker_losses,
        result.respawns,
        t.unavailable_refusals,
        result.broken_pipe,
    ));
}

fn install_signal_cancel() -> Arc<AtomicBool> {
    SIGNAL_CANCEL.store(false, Ordering::Release);
    #[cfg(unix)]
    {
        extern "C" fn on_signal(_sig: libc::c_int) {
            SIGNAL_CANCEL.store(true, Ordering::Release);
        }
        // SAFETY: async-signal-safe store to a static AtomicBool.
        unsafe {
            let h = on_signal as *const () as libc::sighandler_t;
            if libc::signal(libc::SIGINT, h) == libc::SIG_ERR
                || libc::signal(libc::SIGTERM, h) == libc::SIG_ERR
            {
                // Best-effort handler registration.
            }
        }
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_out = Arc::clone(&cancel);
    if std::thread::Builder::new()
        .name("mesh-sig-watch".to_owned())
        .spawn(move || {
            while !SIGNAL_CANCEL.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(25));
                if Arc::strong_count(&cancel) == 1 {
                    return;
                }
            }
            cancel.store(true, Ordering::Release);
        })
        .is_err()
    {
        // Signal watcher is best-effort; coordinator finishes normally without it.
    }
    cancel_out
}
