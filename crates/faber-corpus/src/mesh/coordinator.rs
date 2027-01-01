//! Single-owner `MixedWaitOwner` coordinator reactor loop for the FCH1 mesh corpus runner.
//!
//! Binds the coordinator `MeshNode` (`node_id = 65000`, `PeerAdmission::Dynamic`), registers it
//! alongside `ProcessPool` on one [`MixedWaitOwner`], drives [`MeshScheduler`] dispatch/cancel/
//! timeout/respawn logic, and streams ordered contiguous-prefix JSONL via [`JsonlOutputSink`].

#[cfg(test)]
#[path = "coordinator_test.rs"]
mod coordinator_test;

use super::coordinator_spawn::{
    self, LocalSpawnConfig, LocalWorkerSpec, WorkerLaunchKind, add_plain_link, call_async,
    node_bound_addr, start_mesh_node,
};
use super::jsonl_stream::JsonlOutputSink;
use super::judge::TargetSummary;
use super::protocol::{
    COORD_DRAIN_ROUTE, COORD_REGISTER_ROUTE, CompileCaseResponse, DrainNotice, RegisterAck,
    RegisterRequest, TargetJobResponse, Tier,
};
use super::scheduler::{MeshScheduler, SchedulerAction, SchedulerConfig, SchedulerTelemetry};
use super::target_worker::TlsOptions;
use super::target_worker_pool::{leaf, map_get, map_int, map_str};
use crate::manifest::ManifestCase;
use faber_leaf::mesh::MeshReadinessFilter;
use faber_leaf::mixed_wait::MixedWaitOwner;
use faber_leaf::readiness::{RearmStatus, SourceId, WaitStatus};
use faber_leaf::{Arg, Reply};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub(crate) const COORD_NODE_ID: u16 = 65_000;
/// Strictly greater than [`COORD_NODE_ID`] so `coord (65_000) -> bridge (65_001)` satisfies the
/// non-WS `dialer < listener` tie-breaker while local workers (`100..64_999`) also stay below it.
pub(crate) const LOCAL_BRIDGE_NODE_ID: u16 = 65_001;
const MAX_BATCH: usize = 64;
const DEFAULT_MAX_COMPILE_RESPAWNS: u32 = 3;
const IDLE_TICK: Duration = Duration::from_millis(50);

/// Bound endpoints reported once the coordinator node(s) are live and ready for workers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CoordEndpointInfo {
    pub(crate) coord_addr: String,
    pub(crate) local_addr: String,
    pub(crate) coord_node_id: u16,
    pub(crate) local_node_id: u16,
}

/// Configuration for one `run_coordinator` invocation.
#[derive(Clone, Debug)]
pub(crate) struct CoordinatorConfig {
    pub(crate) tier: Tier,
    pub(crate) targets: Vec<String>,
    pub(crate) listen: Option<String>,
    pub(crate) tls: Option<TlsOptions>,
    pub(crate) ws_headers: BTreeMap<String, String>,
    pub(crate) wait_workers: Duration,
    pub(crate) compile_workers: usize,
    pub(crate) max_active_cases: Option<usize>,
    pub(crate) max_retries: Option<u32>,
    pub(crate) job_timeout: Option<Duration>,
    pub(crate) out_dir: Option<PathBuf>,
    pub(crate) local_spawn: Option<LocalSpawnConfig>,
    pub(crate) max_compile_respawns: u32,
    pub(crate) on_ready: Option<mpsc::Sender<CoordEndpointInfo>>,
}

impl CoordinatorConfig {
    #[must_use]
    pub(crate) fn new(tier: Tier, targets: Vec<String>, compile_workers: usize) -> Self {
        Self {
            tier,
            targets,
            listen: None,
            tls: None,
            ws_headers: BTreeMap::new(),
            wait_workers: Duration::from_millis(2_000),
            compile_workers: compile_workers.max(1),
            max_active_cases: None,
            max_retries: None,
            job_timeout: None,
            out_dir: None,
            local_spawn: None,
            max_compile_respawns: DEFAULT_MAX_COMPILE_RESPAWNS,
            on_ready: None,
        }
    }
}

/// Final summaries and reactor telemetry returned after graceful shutdown.
#[derive(Clone, Debug)]
pub(crate) struct CoordinatorResult {
    pub(crate) summaries: Vec<TargetSummary>,
    pub(crate) telemetry: SchedulerTelemetry,
    pub(crate) broken_pipe: bool,
    pub(crate) respawns: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) workers_registered: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) leaked_registrations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallKind {
    Compile,
    Target,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpawnStatus {
    Starting,
    Registered,
    Killing,
    Exited,
}

struct TrackedProc {
    spec: LocalWorkerSpec,
    status: SpawnStatus,
    respawns_used: u32,
}

struct NodeGuard(i64);
impl Drop for NodeGuard {
    fn drop(&mut self) {
        drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(self.0)]));
    }
}

struct ReactorState {
    coord_handle: i64,
    scheduler: MeshScheduler,
    pending_calls: BTreeMap<u64, CallKind>,
    procs: BTreeMap<String, TrackedProc>,
    worker_to_proc: BTreeMap<String, String>,
    next_worker_node_id: u16,
    max_compile_respawns: u32,
    respawns: u32,
    workers_registered: u64,
    discovery_done: bool,
    discovery_deadline: Instant,
    has_remote_listener: bool,
    stop: bool,
    broken_pipe: bool,
}

/// Run the centralized `MixedWaitOwner` mesh coordinator until completion, `cancel`, or `EPIPE`.
///
/// # Errors
///
/// Returns an error if node startup, readiness registration, worker spawning, or non-`BrokenPipe`
/// output writing fails.
pub(super) fn run_coordinator<W: Write>(
    cases: Vec<ManifestCase>,
    cfg: CoordinatorConfig,
    stdout: W,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<CoordinatorResult, String> {
    let mut sink = JsonlOutputSink::new(stdout, cfg.out_dir.as_deref(), &cfg.targets)
        .map_err(|err| format!("open JSONL output sink: {err}"))?;
    let has_remote_listener = cfg
        .listen
        .as_deref()
        .is_some_and(|addr| !addr.starts_with("unix://"));
    let need_tempdir = cfg.listen.is_none() || (has_remote_listener && cfg.local_spawn.is_some());
    let temp_dir = need_tempdir
        .then(tempfile::TempDir::new)
        .transpose()
        .map_err(|err| format!("create coordinator socket dir: {err}"))?;
    let coord_endpoint = cfg.listen.clone().unwrap_or_else(|| {
        let sock = temp_dir
            .as_ref()
            .map_or_else(PathBuf::new, |d| d.path().join("coord.sock"));
        format!("unix://{}", sock.display())
    });

    let coord_handle = start_mesh_node(
        COORD_NODE_ID,
        &coord_endpoint,
        &[COORD_REGISTER_ROUTE, COORD_DRAIN_ROUTE],
        cfg.tls.as_ref(),
        &cfg.ws_headers,
    )?;
    let _coord_guard = NodeGuard(coord_handle);
    let coord_addr = node_bound_addr(coord_handle)?;

    // WHY: local single-threaded compile workers speak unix:// only; bridge through a private
    // Unix node whenever the coordinator binds a remote transport alongside local workers.
    let (_bridge_guard, local_addr, local_node_id) =
        if has_remote_listener && cfg.local_spawn.is_some() {
            let sock = temp_dir
                .as_ref()
                .map_or_else(PathBuf::new, |d| d.path().join("local.sock"));
            let bridge_ep = format!("unix://{}", sock.display());
            let bh = start_mesh_node(
                LOCAL_BRIDGE_NODE_ID,
                &bridge_ep,
                &[],
                None,
                &BTreeMap::new(),
            )?;
            let guard = NodeGuard(bh);
            let baddr = node_bound_addr(bh)?;
            add_plain_link(coord_handle, LOCAL_BRIDGE_NODE_ID, &baddr)?;
            (Some(guard), baddr, LOCAL_BRIDGE_NODE_ID)
        } else {
            (None, coord_addr.clone(), COORD_NODE_ID)
        };

    if let Some(tx) = &cfg.on_ready {
        drop(tx.send(CoordEndpointInfo {
            coord_addr,
            local_addr: local_addr.clone(),
            coord_node_id: COORD_NODE_ID,
            local_node_id,
        }));
    }

    let (planned, next_worker_node_id) = match &cfg.local_spawn {
        Some(sc) => coordinator_spawn::plan_local_workers(sc, &local_addr, local_node_id)?,
        None => (Vec::new(), coordinator_spawn::FIRST_LOCAL_WORKER_NODE_ID),
    };
    let use_pool = !planned.is_empty();
    let mut owner = MixedWaitOwner::new();
    let mesh_src = owner.register_mesh(coord_handle, MeshReadinessFilter::General, MAX_BATCH)?;
    let pool_src = use_pool
        .then(|| owner.register_process_pool(MAX_BATCH))
        .transpose()?;

    let (mut procs, mut worker_to_proc) = (BTreeMap::new(), BTreeMap::new());
    for spec in planned {
        if let Err(err) = coordinator_spawn::spawn_worker(&spec) {
            drop(owner.shutdown());
            coordinator_spawn::shutdown_pool(true);
            return Err(err);
        }
        worker_to_proc.insert(spec.worker_id.clone(), spec.proc_id.clone());
        procs.insert(
            spec.proc_id.clone(),
            TrackedProc {
                spec,
                status: SpawnStatus::Starting,
                respawns_used: 0,
            },
        );
    }

    let mut sched_cfg = SchedulerConfig::default_for(cfg.tier, cfg.targets, cfg.compile_workers);
    if let Some(n) = cfg.max_active_cases {
        sched_cfg.max_active_cases = n.max(1);
    }
    if let Some(n) = cfg.max_retries {
        sched_cfg.max_retries = n;
    }
    if let Some(t) = cfg.job_timeout {
        sched_cfg.compile_timeout = t;
        sched_cfg.target_timeout = t;
    }

    let mut state = ReactorState {
        coord_handle,
        scheduler: MeshScheduler::new(cases, sched_cfg),
        pending_calls: BTreeMap::new(),
        procs,
        worker_to_proc,
        next_worker_node_id,
        max_compile_respawns: cfg.max_compile_respawns,
        respawns: 0,
        workers_registered: 0,
        discovery_done: false,
        discovery_deadline: Instant::now() + cfg.wait_workers,
        has_remote_listener,
        stop: false,
        broken_pipe: false,
    };
    state.maybe_finish_discovery(Instant::now());

    let res = run_event_loop(
        &mut state,
        &mut owner,
        mesh_src,
        pool_src,
        &mut sink,
        cancel.as_ref(),
    );
    let leaked_registrations = owner
        .shutdown()
        .map_or(owner.active_sources(), |_| owner.active_sources());
    if use_pool {
        coordinator_spawn::shutdown_pool(true);
    }
    res?;
    let summaries = state.scheduler.take_summaries();
    if !state.broken_pipe {
        flush_verdicts_and_summaries(&mut state, &mut sink, &summaries)?;
    }
    Ok(CoordinatorResult {
        summaries,
        telemetry: state.scheduler.telemetry().clone(),
        broken_pipe: state.broken_pipe,
        respawns: state.respawns,
        workers_registered: state.workers_registered,
        leaked_registrations,
    })
}

fn run_event_loop<W: Write>(
    state: &mut ReactorState,
    owner: &mut MixedWaitOwner,
    mesh_src: SourceId,
    pool_src: Option<SourceId>,
    sink: &mut JsonlOutputSink<W>,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<(), String> {
    let mut ready = Vec::with_capacity(4);
    while !state.stop {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            state.stop = true;
            break;
        }
        let now = Instant::now();
        state.maybe_finish_discovery(now);
        // Evict any timed-out local compile workers before polling new dispatches so retried
        // work lands on healthy replicas without burning an extra attempt on a dying socket.
        let cancels = state.scheduler.drain_expired(now);
        state.execute_actions(cancels);
        let dispatches = state.scheduler.poll_actions(now);
        state.execute_actions(dispatches);
        flush_verdicts_and_summaries(state, sink, &[])?;
        if state.broken_pipe || state.scheduler.is_done() {
            break;
        }
        let deadline = state.next_wait_deadline(now, cancel.is_some());
        match owner.wait_into(Some(deadline), 8, &mut ready) {
            Ok(WaitStatus::Ready(_)) => {
                for item in &ready {
                    if item.source == mesh_src {
                        let drained = match state.drain_mesh_events(owner, mesh_src) {
                            Ok(count) => count,
                            Err(_err) if cancel_requested(cancel) => {
                                state.stop = true;
                                return Ok(());
                            }
                            Err(err) => {
                                return Err(format!("drain coordinator mesh source: {err}"));
                            }
                        };
                        owner.record_drained(mesh_src, drained);
                        let status = match owner.finish_source_turn(mesh_src) {
                            Ok(status) => status,
                            Err(_err) if cancel_requested(cancel) => return Ok(()),
                            Err(err) => {
                                return Err(format!("re-arm coordinator mesh source: {err}"));
                            }
                        };
                        if finish_source_status(
                            status,
                            RequiredSource::CoordinatorMesh,
                            required_source_lost(state, cancel),
                        )? {
                            state.stop = true;
                        }
                    } else if pool_src == Some(item.source) {
                        let drained = match state.drain_pool_events(owner, item.source) {
                            Ok(count) => count,
                            Err(_err) if cancel_requested(cancel) => {
                                state.stop = true;
                                return Ok(());
                            }
                            Err(err) => {
                                return Err(format!("drain local worker pool source: {err}"));
                            }
                        };
                        owner.record_drained(item.source, drained);
                        let status = match owner.finish_source_turn(item.source) {
                            Ok(status) => status,
                            Err(_err) if cancel_requested(cancel) => return Ok(()),
                            Err(err) => {
                                return Err(format!("re-arm local worker pool source: {err}"));
                            }
                        };
                        if finish_source_status(
                            status,
                            RequiredSource::WorkerPool,
                            required_source_lost(state, cancel),
                        )? {
                            state.stop = true;
                        }
                    }
                }
            }
            Ok(WaitStatus::TimedOut) => {}
            Ok(WaitStatus::Closed) if cancel_requested(cancel) => break,
            Ok(WaitStatus::Closed) if required_source_lost(state, cancel) => {
                return Err(source_loss_error(RequiredSource::WaitSet));
            }
            Ok(WaitStatus::Closed) => break,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn cancel_requested(cancel: Option<&Arc<AtomicBool>>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
}

fn source_turn_lost(status: RearmStatus) -> bool {
    matches!(status, RearmStatus::Closed | RearmStatus::Rejected)
}

#[derive(Clone, Copy)]
enum RequiredSource {
    CoordinatorMesh,
    WorkerPool,
    WaitSet,
}

fn source_loss_error(source: RequiredSource) -> String {
    match source {
        RequiredSource::CoordinatorMesh => {
            "coordinator mesh source closed while work remained".to_owned()
        }
        RequiredSource::WorkerPool => {
            "local worker pool source closed while work remained".to_owned()
        }
        RequiredSource::WaitSet => "coordinator wait set closed while work remained".to_owned(),
    }
}

fn finish_source_status(
    status: RearmStatus,
    source: RequiredSource,
    required: bool,
) -> Result<bool, String> {
    let lost = source_turn_lost(status);
    if lost && required {
        Err(source_loss_error(source))
    } else {
        Ok(lost)
    }
}

fn required_source_lost(state: &ReactorState, cancel: Option<&Arc<AtomicBool>>) -> bool {
    should_fail_source_loss(
        !state.scheduler.is_done(),
        cancel_requested(cancel),
        state.broken_pipe,
    )
}

fn should_fail_source_loss(work_remains: bool, cancelled: bool, broken_pipe: bool) -> bool {
    work_remains && !cancelled && !broken_pipe
}

impl ReactorState {
    fn maybe_finish_discovery(&mut self, now: Instant) {
        if self.discovery_done {
            return;
        }
        let settled = !self.procs.is_empty()
            && self
                .procs
                .values()
                .all(|p| p.status != SpawnStatus::Starting);
        if now >= self.discovery_deadline || (!self.has_remote_listener && settled) {
            self.discovery_done = true;
            self.scheduler.mark_worker_discovery_complete();
        }
    }

    fn next_wait_deadline(&self, now: Instant, has_cancel: bool) -> Instant {
        let mut dl = self.scheduler.next_deadline().unwrap_or(now + IDLE_TICK);
        if !self.discovery_done {
            dl = dl.min(self.discovery_deadline);
        }
        if has_cancel {
            dl = dl.min(now + IDLE_TICK);
        }
        dl
    }

    fn execute_actions(&mut self, actions: Vec<SchedulerAction>) {
        for action in actions {
            match action {
                SchedulerAction::DispatchCompile {
                    req_id,
                    worker_route,
                    request,
                    ..
                } => {
                    self.dispatch(
                        req_id,
                        &worker_route,
                        CallKind::Compile,
                        request.encode_arg(),
                    );
                }
                SchedulerAction::DispatchTarget {
                    req_id,
                    worker_route,
                    request,
                    ..
                } => {
                    self.dispatch(
                        req_id,
                        &worker_route,
                        CallKind::Target,
                        request.encode_arg(),
                    );
                }
                SchedulerAction::CancelCall { req_id, worker_id } => {
                    self.pending_calls.remove(&req_id);
                    if let Ok(rid) = i64::try_from(req_id) {
                        drop(leaf(
                            "mesh:cancel_call",
                            &[Arg::Int(self.coord_handle), Arg::Int(rid)],
                        ));
                    }
                    self.kill_timed_out_compile_worker(&worker_id);
                }
            }
        }
    }

    fn dispatch(
        &mut self,
        req_id: u64,
        route: &str,
        kind: CallKind,
        encoded: Result<Arg, super::protocol::ProtocolError>,
    ) {
        let res = encoded.map_err(|e| e.to_string()).and_then(|arg| {
            self.pending_calls.insert(req_id, kind);
            call_async(self.coord_handle, req_id, route, arg)
        });
        if let Err(err) = res {
            self.pending_calls.remove(&req_id);
            match kind {
                CallKind::Compile => self.scheduler.on_compile_failed(req_id, err),
                CallKind::Target => self.scheduler.on_target_failed(req_id, err),
            }
        }
    }

    fn drain_mesh_events(
        &mut self,
        owner: &mut MixedWaitOwner,
        source: SourceId,
    ) -> Result<usize, String> {
        let evs = owner.drain_source(source)?;
        let count = evs.len();
        for ev in evs {
            if let Reply::Map(rows) = ev {
                match map_str(&rows, "kind") {
                    Some("request") => self.on_inbound_request(&rows),
                    Some("reply") => self.on_inbound_reply(&rows),
                    Some("shutdown") => self.stop = true,
                    _ => {}
                }
            }
        }
        Ok(count)
    }

    fn on_inbound_request(&mut self, rows: &[(String, Reply)]) {
        let Some(in_id) = map_int(rows, "in_id") else {
            return;
        };
        let route = map_str(rows, "route").unwrap_or("");
        let payload = map_get(rows, "payload").unwrap_or(&Reply::Nil);
        match route {
            COORD_REGISTER_ROUTE => match RegisterRequest::decode_reply(payload) {
                Ok(reg) => {
                    if let Some(pid) = self.worker_to_proc.get(&reg.worker_id)
                        && let Some(t) = self.procs.get_mut(pid)
                    {
                        t.status = SpawnStatus::Registered;
                    }
                    self.workers_registered = self.workers_registered.saturating_add(1);
                    self.scheduler.on_worker_registered(reg);
                    reply_ack(self.coord_handle, in_id, true, None);
                }
                Err(err) => reply_ack(self.coord_handle, in_id, false, Some(err.to_string())),
            },
            COORD_DRAIN_ROUTE => match DrainNotice::decode_reply(payload) {
                Ok(notice) => {
                    self.scheduler.on_worker_draining(&notice.worker_id);
                    drop(leaf(
                        "mesh:reply",
                        &[
                            Arg::Int(self.coord_handle),
                            Arg::Int(in_id),
                            Arg::Bool(true),
                        ],
                    ));
                }
                Err(err) => reply_err(self.coord_handle, in_id, &err.to_string()),
            },
            other => reply_err(
                self.coord_handle,
                in_id,
                &format!("unknown route `{other}`"),
            ),
        }
    }

    fn on_inbound_reply(&mut self, rows: &[(String, Reply)]) {
        let Some(req_id) = map_int(rows, "req_id").and_then(|v| u64::try_from(v).ok()) else {
            return;
        };
        let Some(kind) = self.pending_calls.remove(&req_id) else {
            return;
        };
        if !matches!(map_get(rows, "ok"), Some(Reply::Bool(true))) {
            let msg = map_str(rows, "error").unwrap_or("remote_error").to_owned();
            if matches!(
                msg.as_str(),
                "no_route" | "peer_disconnected" | "link_closed" | "connection_reset"
            ) && let Some(wid) = self.scheduler.inflight_worker_id(req_id)
            {
                self.scheduler.on_worker_disconnected(&wid);
                if self.scheduler.inflight_worker_id(req_id).is_none() {
                    return;
                }
            }
            return match kind {
                CallKind::Compile => self.scheduler.on_compile_failed(req_id, msg),
                CallKind::Target => self.scheduler.on_target_failed(req_id, msg),
            };
        }
        let data = map_get(rows, "data").unwrap_or(&Reply::Nil);
        match kind {
            CallKind::Compile => match CompileCaseResponse::decode_reply(data) {
                Ok(resp) => self.scheduler.on_compile_complete(req_id, resp),
                Err(err) => self.scheduler.on_compile_failed(req_id, err.to_string()),
            },
            CallKind::Target => match TargetJobResponse::decode_reply(data) {
                Ok(resp) => self.scheduler.on_target_complete(req_id, resp),
                Err(err) => self.scheduler.on_target_failed(req_id, err.to_string()),
            },
        }
    }

    fn drain_pool_events(
        &mut self,
        owner: &mut MixedWaitOwner,
        source: SourceId,
    ) -> Result<usize, String> {
        let evs = owner.drain_source(source)?;
        let count = evs.len();
        for ev in evs {
            if let Some((proc_id, code, sig)) = coordinator_spawn::extract_exit_event(&ev) {
                self.on_worker_exit(&proc_id, code, sig);
            }
        }
        Ok(count)
    }

    fn kill_timed_out_compile_worker(&mut self, worker_id: &str) {
        let Some(proc_id) = self.worker_to_proc.get(worker_id).cloned() else {
            return;
        };
        let Some(will_respawn) = self.procs.get_mut(&proc_id).and_then(|t| {
            let is_compile = matches!(t.spec.kind, WorkerLaunchKind::Compile);
            let live = matches!(t.status, SpawnStatus::Starting | SpawnStatus::Registered);
            if !is_compile || !live {
                return None;
            }
            t.status = SpawnStatus::Killing;
            let limit = COORD_NODE_ID.min(t.spec.coord_node_id);
            Some(
                !self.stop
                    && t.respawns_used < self.max_compile_respawns
                    && self.next_worker_node_id < limit,
            )
        }) else {
            return;
        };
        coordinator_spawn::cancel_worker(&proc_id);
        if will_respawn {
            // Hold `resolve_unavailable` until `on_worker_exit` spawns the replacement.
            self.scheduler.set_discovery_pending();
        }
        self.scheduler.on_worker_disconnected(worker_id);
    }

    fn on_worker_exit(&mut self, proc_id: &str, exit_code: i64, signal: i64) {
        coordinator_spawn::ack_worker_exit(proc_id);
        let Some((worker_id, candidate)) = self.procs.get_mut(proc_id).map(|t| {
            let was_killing = t.status == SpawnStatus::Killing;
            t.status = SpawnStatus::Exited;
            let crashed = exit_code != 0 || signal != 0 || was_killing;
            let is_compile = matches!(t.spec.kind, WorkerLaunchKind::Compile);
            let cand = (crashed && is_compile && t.respawns_used < self.max_compile_respawns)
                .then(|| (t.spec.clone(), t.respawns_used + 1));
            (t.spec.worker_id.clone(), cand)
        }) else {
            return;
        };
        let prev_discovery_done = self.discovery_done;
        let will_attempt_respawn = !self.stop
            && candidate.as_ref().is_some_and(|(orig, _)| {
                self.next_worker_node_id < COORD_NODE_ID.min(orig.coord_node_id)
            });
        if will_attempt_respawn {
            // Hold `resolve_unavailable` while the crashed compile worker respawns.
            self.scheduler.set_discovery_pending();
        }
        self.scheduler.on_worker_disconnected(&worker_id);
        let mut respawned = false;
        if !self.stop
            && !self.scheduler.is_done()
            && let Some((orig, attempt)) = candidate
            && self.next_worker_node_id < COORD_NODE_ID.min(orig.coord_node_id)
        {
            let nid = self.next_worker_node_id;
            self.next_worker_node_id = nid.saturating_add(1);
            let new_spec = coordinator_spawn::respawn_spec(&orig, nid, attempt);
            if coordinator_spawn::spawn_worker(&new_spec).is_ok() {
                respawned = true;
                self.respawns = self.respawns.saturating_add(1);
                self.scheduler.set_discovery_pending();
                self.discovery_done = false;
                self.discovery_deadline = Instant::now() + Duration::from_secs(5);
                self.worker_to_proc
                    .insert(new_spec.worker_id.clone(), new_spec.proc_id.clone());
                self.procs.insert(
                    new_spec.proc_id.clone(),
                    TrackedProc {
                        spec: new_spec,
                        status: SpawnStatus::Starting,
                        respawns_used: attempt,
                    },
                );
            }
        }
        if will_attempt_respawn && !respawned && prev_discovery_done {
            self.discovery_done = true;
            self.scheduler.mark_worker_discovery_complete();
        }
    }
}

fn flush_verdicts_and_summaries<W: Write>(
    state: &mut ReactorState,
    sink: &mut JsonlOutputSink<W>,
    summaries: &[TargetSummary],
) -> Result<(), String> {
    let verdicts = state.scheduler.drain_verdicts();
    if verdicts.is_empty() && summaries.is_empty() {
        return Ok(());
    }
    match write_without_sigpipe(|| sink.write_all(&verdicts, summaries)) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => {
            state.broken_pipe = true;
            state.stop = true;
            Ok(())
        }
        Err(err) => Err(format!("write JSONL output: {err}")),
    }
}

// WHY: the CLI restores SIGPIPE to SIG_DFL. Block it on the owner thread around stdout writes,
// consume any pending SIGPIPE generated by EPIPE, and restore the caller's signal mask so a closed
// downstream pipe triggers graceful pool/node cleanup instead of terminating the coordinator.
#[cfg(unix)]
fn write_without_sigpipe(f: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    // SAFETY: manipulates only the calling thread's SIGPIPE mask with initialized sigsets.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        let mut old: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGPIPE);
        let mask_error = libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut old);
        if mask_error != 0 {
            return Err(io::Error::from_raw_os_error(mask_error));
        }
        let mut pending: libc::sigset_t = std::mem::zeroed();
        libc::sigpending(&mut pending);
        let already_pending = libc::sigismember(&pending, libc::SIGPIPE) == 1;
        let result = f();
        libc::sigpending(&mut pending);
        if libc::sigismember(&pending, libc::SIGPIPE) == 1
            && !already_pending
            && result
                .as_ref()
                .is_err_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
        {
            let mut signal = 0;
            libc::sigwait(&set, &mut signal);
        }
        libc::pthread_sigmask(libc::SIG_SETMASK, &old, std::ptr::null_mut());
        result
    }
}

#[cfg(not(unix))]
fn write_without_sigpipe(f: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    f()
}

fn reply_ack(handle: i64, in_id: i64, accepted: bool, reason: Option<String>) {
    let fallback = reason.clone().unwrap_or_default();
    let ack = RegisterAck { accepted, reason };
    match ack.encode_arg() {
        Ok(arg) => drop(leaf(
            "mesh:reply",
            &[Arg::Int(handle), Arg::Int(in_id), arg],
        )),
        Err(_) => reply_err(handle, in_id, &fallback),
    }
}

fn reply_err(handle: i64, in_id: i64, msg: &str) {
    drop(leaf(
        "mesh:reply_error",
        &[Arg::Int(handle), Arg::Int(in_id), Arg::Str(msg.to_owned())],
    ));
}
