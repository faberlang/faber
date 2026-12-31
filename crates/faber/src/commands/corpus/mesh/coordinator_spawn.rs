//! Local worker planning, spawning, respawn, and exit handling for the FCH1 mesh coordinator.
//!
//! Spawns single-threaded resident compile workers (`--internal-corpus-compile-worker`),
//! built-in Rust check-tier workers (`faber corpus worker`, one process per checker family so
//! each owns its own `process_pool` event queue cleanly), and optional external native `FCH1`
//! workers (`c-go`, `ts`, `python`) via `faber-leaf::process_pool`.

use super::protocol::Tier;
use super::run_exec::DEFAULT_RUN_TARGETS;
use super::target_worker::TlsOptions;
use super::target_worker_pool::{leaf, map_int, map_str};
use faber_leaf::{Arg, Reply};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// First mesh node ID assigned to locally spawned workers (well below coordinator `65_000` and bridge `65_001`).
pub(crate) const FIRST_LOCAL_WORKER_NODE_ID: u16 = 100;
/// Grace period before `processus:pool_cancel` escalates from `SIGTERM` to `SIGKILL`.
const COMPILE_CANCEL_GRACE_MS: i64 = 150;

/// Kind of worker launched by the coordinator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WorkerLaunchKind {
    Compile,
    TargetFamily(String),
    ExternalNative(String),
}

/// Concrete `processus:pool_spawn` launch specification for one local worker process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalWorkerSpec {
    pub(crate) proc_id: String,
    pub(crate) worker_id: String,
    pub(crate) node_id: u16,
    pub(crate) coord_node_id: u16,
    pub(crate) argv: Vec<String>,
    pub(crate) cwd: Option<String>,
    pub(crate) kind: WorkerLaunchKind,
}

/// Optional explicit executable/script paths for external native `FCH1` workers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExternalWorkerPaths {
    pub(crate) c_go: Option<PathBuf>,
    pub(crate) ts: Option<PathBuf>,
    pub(crate) python: Option<PathBuf>,
}

/// Inputs used to plan the local worker fleet once the coordinator socket is bound.
#[derive(Clone, Debug)]
pub(crate) struct LocalSpawnConfig {
    pub(crate) targets: Vec<String>,
    pub(crate) tier: Tier,
    pub(crate) compile_workers: usize,
    pub(crate) library_home: Option<PathBuf>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) external: ExternalWorkerPaths,
}

/// Plan all local compile, built-in target, and external native worker processes.
///
/// # Errors
///
/// Returns an error if the current executable cannot be resolved, if an explicitly supplied
/// external worker path does not exist, or if required interpreter tooling is missing.
pub(crate) fn plan_local_workers(
    cfg: &LocalSpawnConfig,
    connect_addr: &str,
    coord_node_id: u16,
) -> Result<(Vec<LocalWorkerSpec>, u16), String> {
    let exe = std::env::current_exe()
        .map_err(|err| format!("cannot locate current faber executable: {err}"))?;
    let exe_str = exe.to_string_lossy().into_owned();
    let repo_root = discover_repo_root(&exe);
    let mut specs = Vec::new();
    let mut next_id = FIRST_LOCAL_WORKER_NODE_ID;
    let compile_count = cfg.compile_workers.max(1);

    for idx in 0..compile_count {
        let worker_id = format!("compile-{}", idx + 1);
        let node_id = alloc_node_id(&mut next_id, coord_node_id)?;
        let mut argv = vec![
            exe_str.clone(),
            "--internal-corpus-compile-worker".to_owned(),
            "--connect".to_owned(),
            connect_addr.to_owned(),
            "--worker-id".to_owned(),
            worker_id.clone(),
            "--node-id".to_owned(),
            node_id.to_string(),
            "--coord-node-id".to_owned(),
            coord_node_id.to_string(),
        ];
        push_opt_path(&mut argv, "--library-home", cfg.library_home.as_deref());
        push_opt_path(&mut argv, "--cache-dir", cfg.cache_dir.as_deref());
        specs.push(spec(
            worker_id,
            node_id,
            coord_node_id,
            argv,
            WorkerLaunchKind::Compile,
        ));
    }

    let slots = compile_count.clamp(1, 4);
    if cfg.tier == Tier::Run {
        let run_targets: Vec<&str> = cfg
            .targets
            .iter()
            .map(String::as_str)
            .filter(|t| DEFAULT_RUN_TARGETS.contains(t))
            .collect();
        if !run_targets.is_empty() {
            let worker_id = "run-1".to_owned();
            let node_id = alloc_node_id(&mut next_id, coord_node_id)?;
            let mut argv = vec![
                exe_str,
                "corpus".to_owned(),
                "worker".to_owned(),
                "--connect".to_owned(),
                connect_addr.to_owned(),
                "--worker-id".to_owned(),
                worker_id.clone(),
                "--node-id".to_owned(),
                node_id.to_string(),
                "--coord-node-id".to_owned(),
                coord_node_id.to_string(),
                "--targets".to_owned(),
                run_targets.join(","),
                "--slots".to_owned(),
                slots.to_string(),
                "--tier".to_owned(),
                cfg.tier.as_str().to_owned(),
            ];
            push_opt_path(&mut argv, "--cache-dir", cfg.cache_dir.as_deref());
            specs.push(spec(
                worker_id,
                node_id,
                coord_node_id,
                argv,
                WorkerLaunchKind::TargetFamily("run".to_owned()),
            ));
        }
        return Ok((specs, next_id));
    }
    for (family, members) in partition_builtin_targets(&cfg.targets) {
        let worker_id = format!("{family}-1");
        let node_id = alloc_node_id(&mut next_id, coord_node_id)?;
        let mut argv = vec![
            exe_str.clone(),
            "corpus".to_owned(),
            "worker".to_owned(),
            "--connect".to_owned(),
            connect_addr.to_owned(),
            "--worker-id".to_owned(),
            worker_id.clone(),
            "--node-id".to_owned(),
            node_id.to_string(),
            "--coord-node-id".to_owned(),
            coord_node_id.to_string(),
            "--targets".to_owned(),
            members.join(","),
            "--slots".to_owned(),
            slots.to_string(),
            "--tier".to_owned(),
            cfg.tier.as_str().to_owned(),
        ];
        push_opt_path(&mut argv, "--cache-dir", cfg.cache_dir.as_deref());
        let kind = WorkerLaunchKind::TargetFamily(family.to_owned());
        specs.push(spec(worker_id, node_id, coord_node_id, argv, kind));
    }

    let root = repo_root.as_deref();
    if let Some(s) = plan_c_go_worker(cfg, root, connect_addr, coord_node_id, slots, &mut next_id)?
    {
        specs.push(s);
    }
    let ts_rt = root
        .map(|r| r.join("emitters-rs/ts/runtime"))
        .filter(|p| p.is_dir());
    if let Some(s) = plan_script_worker(
        cfg.targets.iter().any(|t| t == "ts"),
        cfg.external.ts.as_deref(),
        root.map(|r| r.join("tools/corpus-workers/ts/worker.mjs")),
        ("ts", "ts-1", "--ts-worker", "node", &["mjs", "js"]),
        ts_rt.as_deref().map(|p| ("--runtime-dir", p)),
        connect_addr,
        coord_node_id,
        slots,
        &mut next_id,
    )? {
        specs.push(s);
    }
    if let Some(s) = plan_script_worker(
        cfg.targets.iter().any(|t| t == "python"),
        cfg.external.python.as_deref(),
        root.map(|r| r.join("tools/corpus-workers/python/worker.py")),
        ("python", "py-1", "--python-worker", "python3", &["py"]),
        None,
        connect_addr,
        coord_node_id,
        slots,
        &mut next_id,
    )? {
        specs.push(s);
    }
    Ok((specs, next_id))
}

fn partition_builtin_targets(targets: &[String]) -> Vec<(&'static str, Vec<&str>)> {
    let (mut rust, mut apple, mut gpu_ir, mut ext) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for target in targets {
        match target.as_str() {
            "rust" => rust.push("rust"),
            "swift" | "metal" => apple.push(target.as_str()),
            "llvm" | "wgsl" | "cuda" | "amd" | "stablehlo" => gpu_ir.push(target.as_str()),
            "fortran" | "haskell" | "odin" | "pascal" | "cobol" | "sexp" => {
                ext.push(target.as_str());
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (name, list) in [
        ("rust", rust),
        ("apple", apple),
        ("gpu-ir", gpu_ir),
        ("extended", ext),
    ] {
        if !list.is_empty() {
            out.push((name, list));
        }
    }
    out
}

fn plan_c_go_worker(
    cfg: &LocalSpawnConfig,
    repo_root: Option<&Path>,
    connect_addr: &str,
    coord_node_id: u16,
    slots: usize,
    next_id: &mut u16,
) -> Result<Option<LocalWorkerSpec>, String> {
    let want_c = cfg.targets.iter().any(|t| t == "c");
    let want_go = cfg.targets.iter().any(|t| t == "go");
    if !want_c && !want_go {
        return Ok(None);
    }
    let bin = match &cfg.external.c_go {
        Some(path) if path.is_file() => path.clone(),
        Some(path) => return Err(format!("--c-go-worker not found: {}", path.display())),
        None => {
            let Some(found) = repo_root
                .map(|r| r.join("tools/corpus-workers/c-go/corpus-c-go-worker"))
                .filter(|p| p.is_file())
            else {
                return Ok(None);
            };
            found
        }
    };
    let node_id = alloc_node_id(next_id, coord_node_id)?;
    let mut argv = vec![bin.to_string_lossy().into_owned()];
    append_worker_args(
        &mut argv,
        connect_addr,
        "c-go-1",
        node_id,
        coord_node_id,
        slots,
    );
    argv.push(format!("--enable-c={want_c}"));
    argv.push(format!("--enable-go={want_go}"));
    if let Some(root) = repo_root {
        let c_inc = root.join("emitters-rs/c/runtime/c");
        if want_c && c_inc.is_dir() {
            push_opt_path(&mut argv, "--c-include-dir", Some(&c_inc));
        }
        let go_rt = root.join("emitters-rs/go/runtime");
        if want_go && go_rt.is_dir() {
            push_opt_path(&mut argv, "--go-runtime-dir", Some(&go_rt));
        }
    }
    Ok(Some(spec(
        "c-go-1".to_owned(),
        node_id,
        coord_node_id,
        argv,
        WorkerLaunchKind::ExternalNative("c-go".to_owned()),
    )))
}

#[allow(clippy::too_many_arguments)]
fn plan_script_worker(
    wanted: bool,
    explicit: Option<&Path>,
    discovered: Option<PathBuf>,
    meta: (&str, &str, &str, &str, &[&str]),
    extra_path: Option<(&str, &Path)>,
    connect_addr: &str,
    coord_node_id: u16,
    slots: usize,
    next_id: &mut u16,
) -> Result<Option<LocalWorkerSpec>, String> {
    if !wanted {
        return Ok(None);
    }
    let (label, worker_id, flag, interp, exts) = meta;
    let path = match explicit {
        Some(p) if p.is_file() => p.to_path_buf(),
        Some(p) => return Err(format!("{flag} not found: {}", p.display())),
        None => {
            let Some(found) = discovered.filter(|p| p.is_file() && tool_on_path(interp)) else {
                return Ok(None);
            };
            found
        }
    };
    let node_id = alloc_node_id(next_id, coord_node_id)?;
    let mut argv = script_argv(&path, interp, exts)?;
    append_worker_args(
        &mut argv,
        connect_addr,
        worker_id,
        node_id,
        coord_node_id,
        slots,
    );
    if let Some((opt, p)) = extra_path {
        push_opt_path(&mut argv, opt, Some(p));
    }
    Ok(Some(spec(
        worker_id.to_owned(),
        node_id,
        coord_node_id,
        argv,
        WorkerLaunchKind::ExternalNative(label.to_owned()),
    )))
}

/// Build a respawned copy of `orig` with a fresh `proc_id`, `worker_id`, and `node_id`.
#[must_use]
pub(crate) fn respawn_spec(orig: &LocalWorkerSpec, node_id: u16, attempt: u32) -> LocalWorkerSpec {
    let base = orig.worker_id.split("-r").next().unwrap_or(&orig.worker_id);
    let worker_id = format!("{base}-r{attempt}");
    let mut argv = orig.argv.clone();
    rewrite_flag(&mut argv, "--worker-id", &worker_id);
    rewrite_flag(&mut argv, "--node-id", &node_id.to_string());
    spec(
        worker_id,
        node_id,
        orig.coord_node_id,
        argv,
        orig.kind.clone(),
    )
}

/// Spawn one worker via `processus:pool_spawn`.
///
/// # Errors
///
/// Returns an error if the process pool rejects the spawn request.
pub(crate) fn spawn_worker(s: &LocalWorkerSpec) -> Result<(), String> {
    let cwd = s.cwd.as_ref().map_or(Arg::Nil, |d| Arg::Str(d.clone()));
    let args = [
        Arg::Str(s.proc_id.clone()),
        Arg::Str(s.worker_id.clone()),
        Arg::Strs(s.argv.clone()),
        cwd,
        Arg::Nil,
        Arg::Int(-1),
    ];
    drop(leaf("processus:pool_spawn", &args).map_err(|e| format!("spawn `{}`: {e}", s.proc_id))?);
    Ok(())
}

pub(crate) fn cancel_worker(proc_id: &str) {
    drop(leaf(
        "processus:pool_cancel",
        &[
            Arg::Str(proc_id.to_owned()),
            Arg::Int(COMPILE_CANCEL_GRACE_MS),
        ],
    ));
}

pub(crate) fn ack_worker_exit(proc_id: &str) {
    drop(leaf("processus:pool_ack", &[Arg::Str(proc_id.to_owned())]));
}

pub(crate) fn shutdown_pool(kill_children: bool) {
    drop(leaf("processus:pool_shutdown", &[Arg::Bool(kill_children)]));
}

#[must_use]
pub(crate) fn extract_exit_event(reply: &Reply) -> Option<(String, i64, i64)> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    if map_str(rows, "stream") != Some("exit") {
        return None;
    }
    let id = map_str(rows, "id")?.to_owned();
    Some((
        id,
        map_int(rows, "exit_code").unwrap_or(-1),
        map_int(rows, "signal").unwrap_or(0),
    ))
}

#[must_use]
pub(crate) fn discover_repo_root(exe: &Path) -> Option<PathBuf> {
    for start in [
        std::env::current_dir().ok(),
        exe.parent().map(Path::to_path_buf),
    ]
    .into_iter()
    .flatten()
    {
        let mut cur = start.as_path();
        loop {
            if cur.join("tools/corpus-workers").is_dir() {
                return Some(cur.to_path_buf());
            }
            let Some(parent) = cur.parent() else { break };
            cur = parent;
        }
    }
    None
}

pub(super) fn start_mesh_node(
    node_id: u16,
    endpoint: &str,
    routes: &[&str],
    tls: Option<&TlsOptions>,
    headers: &BTreeMap<String, String>,
) -> Result<i64, String> {
    let route_list: Vec<String> = routes.iter().map(|s| (*s).to_owned()).collect();
    let args = [
        Arg::Int(i64::from(node_id)),
        Arg::Str(endpoint.to_owned()),
        Arg::Strs(route_list),
        encode_tls(tls, endpoint),
        encode_headers(headers, endpoint),
        Arg::Bool(true),
        Arg::Nil,
    ];
    match leaf("mesh:start_node", &args)? {
        Reply::Int(handle) => Ok(handle),
        _ => Err("mesh:start_node returned unexpected reply".to_owned()),
    }
}

pub(super) fn node_bound_addr(handle: i64) -> Result<String, String> {
    match leaf("mesh:addr", &[Arg::Int(handle)])? {
        Reply::Str(addr) if !addr.contains("://") && addr.starts_with('/') => {
            Ok(format!("unix://{addr}"))
        }
        Reply::Str(addr) => Ok(addr),
        _ => Err("mesh:addr returned unexpected reply".to_owned()),
    }
}

pub(super) fn add_plain_link(handle: i64, peer_id: u16, endpoint: &str) -> Result<(), String> {
    let args = [
        Arg::Int(handle),
        Arg::Int(i64::from(peer_id)),
        Arg::Str(endpoint.to_owned()),
        Arg::Nil,
        Arg::Nil,
    ];
    drop(leaf("mesh:add_link", &args)?);
    Ok(())
}

pub(super) fn call_async(
    handle: i64,
    req_id: u64,
    route: &str,
    payload: Arg,
) -> Result<(), String> {
    let id = i64::try_from(req_id).map_err(|_| "request id overflow".to_owned())?;
    let args = [
        Arg::Int(handle),
        Arg::Int(id),
        Arg::Str(route.to_owned()),
        payload,
    ];
    drop(leaf("mesh:call_async", &args)?);
    Ok(())
}

fn spec(
    worker_id: String,
    node_id: u16,
    coord_node_id: u16,
    argv: Vec<String>,
    kind: WorkerLaunchKind,
) -> LocalWorkerSpec {
    LocalWorkerSpec {
        proc_id: worker_id.clone(),
        worker_id,
        node_id,
        coord_node_id,
        argv,
        cwd: None,
        kind,
    }
}

fn append_worker_args(
    argv: &mut Vec<String>,
    connect_addr: &str,
    worker_id: &str,
    node_id: u16,
    coord_node_id: u16,
    slots: usize,
) {
    argv.extend([
        "--connect".to_owned(),
        connect_addr.to_owned(),
        "--worker-id".to_owned(),
        worker_id.to_owned(),
        "--node-id".to_owned(),
        node_id.to_string(),
        "--coord-node-id".to_owned(),
        coord_node_id.to_string(),
        "--slots".to_owned(),
        slots.to_string(),
    ]);
}

fn push_opt_path(argv: &mut Vec<String>, flag: &str, path: Option<&Path>) {
    if let Some(p) = path {
        argv.push(flag.to_owned());
        argv.push(p.to_string_lossy().into_owned());
    }
}

fn alloc_node_id(next_id: &mut u16, coord_node_id: u16) -> Result<u16, String> {
    let limit = super::coordinator::COORD_NODE_ID.min(coord_node_id);
    let id = *next_id;
    if id >= limit || id == u16::MAX {
        return Err("exhausted local mesh worker node IDs".to_owned());
    }
    *next_id = id.saturating_add(1);
    Ok(id)
}

fn script_argv(path: &Path, interp: &str, exts: &[&str]) -> Result<Vec<String>, String> {
    let is_script = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| exts.contains(&e));
    if !is_script {
        return Ok(vec![path.to_string_lossy().into_owned()]);
    }
    if !tool_on_path(interp) {
        return Err(format!(
            "interpreter `{interp}` not found on PATH for {}",
            path.display()
        ));
    }
    Ok(vec![interp.to_owned(), path.to_string_lossy().into_owned()])
}

fn tool_on_path(name: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|pv| std::env::split_paths(&pv).any(|dir| dir.join(name).is_file()))
}

fn rewrite_flag(argv: &mut [String], flag: &str, new_value: &str) {
    for idx in 0..argv.len().saturating_sub(1) {
        if argv[idx] == flag {
            argv[idx + 1] = new_value.to_owned();
            return;
        }
    }
}

fn encode_tls(tls: Option<&TlsOptions>, endpoint: &str) -> Arg {
    let (Some(o), true) = (
        tls,
        endpoint.starts_with("tls://") || endpoint.starts_with("wss://"),
    ) else {
        return Arg::Nil;
    };
    let mut rows: Vec<_> = [
        ("cert", &o.cert),
        ("key", &o.key),
        ("ca", &o.ca),
        ("server_name", &o.server_name),
    ]
    .into_iter()
    .filter_map(|(k, v)| v.as_ref().map(|s| (k.to_owned(), Arg::Str(s.clone()))))
    .collect();
    if !o.pinned_peers.is_empty() {
        rows.push(("pinned_peers".to_owned(), Arg::Strs(o.pinned_peers.clone())));
    }
    Arg::Map(rows)
}

fn encode_headers(headers: &BTreeMap<String, String>, endpoint: &str) -> Arg {
    if headers.is_empty() || !(endpoint.starts_with("ws://") || endpoint.starts_with("wss://")) {
        Arg::Nil
    } else {
        Arg::Map(
            headers
                .iter()
                .map(|(k, v)| (k.clone(), Arg::Str(v.clone())))
                .collect(),
        )
    }
}
