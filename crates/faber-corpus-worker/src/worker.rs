//! Standalone `FCH1` target-worker reactor loop with exponential-backoff reconnect.
//!
//! Runs one non-blocking owner loop over [`MixedWaitOwner`] (mesh readiness + external wake)
//! dispatching `TargetJobRequest`s onto a bounded worker thread pool of size `config.slots`.

#[cfg(test)]
#[path = "worker_test.rs"]
mod tests;

use crate::protocol::{self, COORD_DRAIN_ROUTE, COORD_REGISTER_ROUTE, TargetCapability};
use crate::worker_pool::{
    CheckerMap, DoneItem, Inflight, JobPool, add_link, backoff_delay, build_drain_arg,
    build_register_arg, call_async, coord_ready, elapsed_ms, leaf, map_int, map_str,
    parse_register_ack, prepare_job, probe_checkers, start_worker_node, timeout_response,
    validate_config,
};
use faber_leaf::mesh::MeshReadinessFilter;
use faber_leaf::mixed_wait::{MixedWaitOwner, ReadySource};
use faber_leaf::readiness::{RearmStatus, SourceId, WaitStatus};
use faber_leaf::{Arg, Reply};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub use crate::worker_types::{TargetChecker, TlsOptions, WorkerConnectConfig, WorkerStats};

pub const DEFAULT_COORD_NODE_ID: u16 = 65_000;
const MAX_BATCH: usize = 64;
const POLL: Duration = Duration::from_millis(20);
const DEFAULT_LINK_TIMEOUT: Duration = Duration::from_secs(5);
const DRAIN_ACK: Duration = Duration::from_millis(500);
const DRAIN_JOBS: Duration = Duration::from_secs(2);

enum Phase {
    WaitRoute(Instant, bool),
    BackoffWait(Instant),
    AwaitAck(i64, Instant, bool),
    Ready(Instant),
    Draining(Option<i64>, Instant, Instant),
}

struct LoopInit {
    cfg: WorkerConnectConfig,
    handle: i64,
    route: String,
    caps: Vec<TargetCapability>,
    checkers: CheckerMap,
    stats: WorkerStats,
    link_timeout: Duration,
}

struct Worker {
    cfg: WorkerConnectConfig,
    handle: i64,
    route: String,
    caps: Vec<TargetCapability>,
    checkers: CheckerMap,
    pool: JobPool,
    done_rx: mpsc::Receiver<DoneItem>,
    inflight: BTreeMap<i64, Inflight>,
    bytes: usize,
    req_seq: i64,
    reconn_used: u32,
    link_timeout: Duration,
    phase: Phase,
    stats: WorkerStats,
    fatal: Option<String>,
    stop: bool,
}

/// Start a local mesh node, register probed capabilities, and serve jobs until `cancel` triggers.
///
/// # Errors
/// Returns an error for invalid config, mesh startup/link failure, rejected registration, or
/// exhausted reconnect attempts.
pub fn run_target_worker(
    cfg: WorkerConnectConfig,
    checkers: Vec<Box<dyn TargetChecker>>,
    cancel: Arc<AtomicBool>,
) -> Result<WorkerStats, String> {
    run_target_worker_with_link_timeout(cfg, checkers, cancel, DEFAULT_LINK_TIMEOUT)
}

/// Same as [`run_target_worker`] with an explicit link/registration timeout.
///
/// # Errors
/// Returns an error for invalid config, mesh startup/link failure, rejected registration, or
/// exhausted reconnect attempts.
pub fn run_target_worker_with_link_timeout(
    cfg: WorkerConnectConfig,
    checkers: Vec<Box<dyn TargetChecker>>,
    cancel: Arc<AtomicBool>,
    link_timeout: Duration,
) -> Result<WorkerStats, String> {
    validate_config(&cfg)?;
    let (caps, map) = probe_checkers(checkers)?;
    let mut stats = WorkerStats {
        advertised_targets: caps.iter().map(|c| c.target.clone()).collect(),
        ..WorkerStats::default()
    };
    if caps.is_empty() {
        return Ok(stats);
    }
    let route = protocol::worker_route(&cfg.worker_id);
    let handle = start_worker_node(&cfg, &route)?;
    stats.bound_addr = match leaf("mesh:addr", &[Arg::Int(handle)]) {
        Ok(Reply::Str(s)) => s,
        _ => String::new(),
    };
    let init = LoopInit {
        cfg,
        handle,
        route,
        caps,
        checkers: map,
        stats,
        link_timeout,
    };
    let res = run_loop(init, &cancel);
    drop(leaf("mesh:stop_node", &[Arg::Int(handle)]));
    res
}

fn run_loop(init: LoopInit, cancel: &Arc<AtomicBool>) -> Result<WorkerStats, String> {
    add_link(init.handle, &init.cfg)?;
    let mut owner = MixedWaitOwner::new();
    let mesh_src = owner.register_mesh(init.handle, MeshReadinessFilter::General, MAX_BATCH)?;
    let (wake_src, wake_n) = owner.register_external_wake()?;
    let (done_tx, done_rx) = mpsc::channel();
    let pool = JobPool::start(init.cfg.slots, &done_tx, &wake_n)?;
    drop(done_tx);
    let mut w = Worker {
        cfg: init.cfg,
        handle: init.handle,
        route: init.route,
        caps: init.caps,
        checkers: init.checkers,
        pool,
        done_rx,
        inflight: BTreeMap::new(),
        bytes: 0,
        req_seq: 1,
        reconn_used: 0,
        link_timeout: init.link_timeout,
        phase: Phase::WaitRoute(Instant::now() + init.link_timeout, false),
        stats: init.stats,
        fatal: None,
        stop: false,
    };
    let mut ready = Vec::with_capacity(4);
    while !w.stop && w.fatal.is_none() {
        w.tick(cancel);
        if w.stop || w.fatal.is_some() {
            break;
        }
        match owner.wait_into(Some(w.next_dl()), 8, &mut ready) {
            Ok(WaitStatus::Ready(_)) => w.dispatch(&mut owner, mesh_src, wake_src, &ready),
            Ok(WaitStatus::TimedOut) => {}
            Ok(WaitStatus::Closed) => w.stop = true,
            Err(e) => {
                w.fatal = Some(e);
                break;
            }
        }
    }
    drop(owner.shutdown());
    cancel_inflight_jobs(&w.inflight);
    let Worker {
        pool, stats, fatal, ..
    } = w;
    pool.shutdown();
    fatal.map_or(Ok(stats), Err)
}

fn cancel_inflight_jobs(inflight: &BTreeMap<i64, Inflight>) {
    for job in inflight.values() {
        job.cancelled.store(true, Ordering::Release);
    }
}

impl Worker {
    fn tick(&mut self, cancel: &Arc<AtomicBool>) {
        self.drain_done();
        self.check_timeouts();
        if cancel.load(Ordering::Acquire) && !matches!(self.phase, Phase::Draining(..)) {
            self.begin_drain();
        }
        let now = Instant::now();
        match self.phase {
            Phase::BackoffWait(dl) if now >= dl => {
                drop(add_link(self.handle, &self.cfg));
                self.phase = Phase::WaitRoute(now + self.link_timeout, true);
            }
            Phase::WaitRoute(_, r)
                if coord_ready(self.handle, self.cfg.coord_node_id, COORD_REGISTER_ROUTE) =>
            {
                self.send_register(r);
            }
            Phase::WaitRoute(dl, _) if now >= dl => {
                self.reconnect("timed out waiting for coordinator route");
            }
            Phase::AwaitAck(_, dl, _) if now >= dl => self.reconnect("registration ack timed out"),
            Phase::Ready(probe) if now >= probe => {
                if coord_ready(self.handle, self.cfg.coord_node_id, COORD_REGISTER_ROUTE) {
                    self.phase = Phase::Ready(now + POLL);
                } else {
                    self.reconnect("coordinator link dropped");
                }
            }
            Phase::Draining(drain_id, ack_dl, jobs_dl) => {
                if (drain_id.is_none() || now >= ack_dl)
                    && (self.inflight.is_empty() || now >= jobs_dl)
                {
                    self.stop = true;
                }
            }
            _ => {}
        }
    }

    fn next_dl(&self) -> Instant {
        let mut dl = self
            .inflight
            .values()
            .filter(|j| !j.replied)
            .filter_map(|j| j.deadline)
            .fold(Instant::now() + POLL, Instant::min);
        match self.phase {
            Phase::WaitRoute(d, _)
            | Phase::BackoffWait(d)
            | Phase::AwaitAck(_, d, _)
            | Phase::Ready(d) => dl = dl.min(d),
            Phase::Draining(_, a, j) => dl = dl.min(a).min(j),
        }
        dl
    }

    fn dispatch(
        &mut self,
        owner: &mut MixedWaitOwner,
        mesh_src: SourceId,
        wake_src: SourceId,
        ready: &[ReadySource],
    ) {
        for item in ready {
            if self.stop || self.fatal.is_some() {
                break;
            }
            if item.source == wake_src {
                let n = self.drain_done();
                owner.record_drained(wake_src, n);
                if let Err(e) = owner.finish_external_wake_turn(wake_src, false) {
                    self.fatal = Some(e);
                    self.stop = true;
                    break;
                }
            } else if item.source == mesh_src {
                match owner.drain_source(mesh_src) {
                    Ok(events) => {
                        let n = events.len();
                        self.process_mesh(events);
                        owner.record_drained(mesh_src, n);
                        match owner.finish_source_turn(mesh_src) {
                            Ok(
                                RearmStatus::Armed | RearmStatus::Ready | RearmStatus::AlreadyArmed,
                            ) => {}
                            Ok(RearmStatus::Closed) => self.stop = true,
                            Ok(RearmStatus::Rejected) => {
                                self.fatal =
                                    Some("mesh source registration was rejected".to_owned());
                                self.stop = true;
                            }
                            Err(e) => {
                                self.fatal = Some(e);
                                self.stop = true;
                            }
                        }
                    }
                    Err(e) => {
                        self.fatal = Some(e);
                        self.stop = true;
                    }
                }
            }
        }
    }

    fn drain_done(&mut self) -> usize {
        let mut n = 0;
        while let Ok((id, resp)) = self.done_rx.try_recv() {
            n += 1;
            let Some(job) = self.inflight.remove(&id) else {
                continue;
            };
            self.bytes = self.bytes.saturating_sub(job.bytes);
            if job.replied {
                continue;
            }
            if let Some(r) = resp {
                if r.ok {
                    self.stats.jobs_completed += 1;
                } else {
                    self.stats.jobs_failed += 1;
                }
                match r.encode_arg() {
                    Ok(a) => self.reply(id, a),
                    Err(e) => self.reply_err(id, &e.to_string()),
                }
            }
        }
        n
    }

    fn check_timeouts(&mut self) {
        let now = Instant::now();
        let mut expired = Vec::new();
        for (&id, j) in &mut self.inflight {
            if !j.replied && j.deadline.is_some_and(|d| now >= d) {
                j.cancelled.store(true, Ordering::Release);
                j.replied = true;
                self.stats.jobs_timed_out += 1;
                if let Ok(a) =
                    timeout_response(&j.job_id, j.timeout_ms, elapsed_ms(j.started)).encode_arg()
                {
                    expired.push((id, a));
                }
            }
        }
        for (id, a) in expired {
            self.reply(id, a);
        }
    }

    fn process_mesh(&mut self, evs: Vec<Reply>) {
        for ev in evs {
            if let Reply::Map(m) = ev {
                match map_str(&m, "kind") {
                    Some("request") => self.on_request(&m),
                    Some("reply") => self.on_reply(&m),
                    Some("inbound_cancel") => {
                        if let Some(j) =
                            map_int(&m, "in_id").and_then(|id| self.inflight.get_mut(&id))
                        {
                            j.cancelled.store(true, Ordering::Release);
                            j.replied = true;
                        }
                    }
                    Some("shutdown") => self.stop = true,
                    _ => {}
                }
            }
        }
    }

    fn on_reply(&mut self, m: &[(String, Reply)]) {
        let Some(req_id) = map_int(m, "req_id") else {
            return;
        };
        match self.phase {
            Phase::AwaitAck(exp, _, reconn) if req_id == exp => self.handle_reg_ack(m, reconn),
            Phase::Draining(Some(exp), ack_dl, jobs_dl) if req_id == exp => {
                self.phase = Phase::Draining(None, ack_dl, jobs_dl);
            }
            _ => {}
        }
    }

    fn handle_reg_ack(&mut self, m: &[(String, Reply)], reconn: bool) {
        let is_ok = matches!(
            m.iter().find(|(k, _)| k == "ok"),
            Some((_, Reply::Bool(true)))
        );
        match parse_register_ack(m) {
            Ok(ack) if ack.accepted => {
                self.stats.registrations += 1;
                if reconn {
                    self.stats.reconnects += 1;
                }
                self.reconn_used = 0;
                self.phase = Phase::Ready(Instant::now() + POLL);
            }
            Ok(ack) => {
                let why = ack.reason.unwrap_or_else(|| "rejected".to_owned());
                self.fatal = Some(format!("registration rejected: {why}"));
            }
            Err(e) if !is_ok && matches!(e.as_str(), "no_route" | "peer_disconnected") => {
                self.reconnect(&format!("register failed: {e}"));
            }
            Err(e) => self.fatal = Some(format!("register failed: {e}")),
        }
    }

    fn on_request(&mut self, m: &[(String, Reply)]) {
        if matches!(self.phase, Phase::Draining(..)) {
            if let Some(id) = map_int(m, "in_id") {
                self.reject(id, "worker draining");
            }
            return;
        }
        let (id, job, inflight) =
            match prepare_job(m, &self.checkers, self.bytes, self.cfg.max_inflight_bytes) {
                Ok(v) => v,
                Err((0, _)) => return,
                Err((id, msg)) => return self.reject(id, &msg),
            };
        let nb = inflight.bytes;
        if let Err(e) = self.pool.enqueue(job) {
            return self.reject(id, &e);
        }
        self.bytes = self.bytes.saturating_add(nb);
        self.inflight.insert(id, inflight);
    }

    fn send_register(&mut self, reconn: bool) {
        let arg = match build_register_arg(&self.cfg, &self.route, &self.caps) {
            Ok(a) => a,
            Err(e) => {
                self.fatal = Some(e);
                return;
            }
        };
        let req_id = self.next_id();
        if let Err(e) = call_async(self.handle, req_id, COORD_REGISTER_ROUTE, arg) {
            return self.reconnect(&format!("register dispatch failed: {e}"));
        }
        self.phase = Phase::AwaitAck(req_id, Instant::now() + self.link_timeout, reconn);
    }

    fn begin_drain(&mut self) {
        let now = Instant::now();
        let drain_id = coord_ready(self.handle, self.cfg.coord_node_id, COORD_DRAIN_ROUTE)
            .then(|| {
                let arg = build_drain_arg(&self.cfg.worker_id)?;
                let req_id = self.next_id();
                call_async(self.handle, req_id, COORD_DRAIN_ROUTE, arg).ok()?;
                self.stats.drain_sent = true;
                Some(req_id)
            })
            .flatten();
        self.phase = Phase::Draining(drain_id, now + DRAIN_ACK, now + DRAIN_JOBS);
    }

    fn reconnect(&mut self, reason: &str) {
        if self.reconn_used >= self.cfg.max_reconnect_attempts {
            self.fatal = Some(format!("{reason} (reconnect budget exhausted)"));
            return;
        }
        self.reconn_used += 1;
        let delay = backoff_delay(
            self.cfg.reconnect_base_delay,
            self.cfg.reconnect_max_delay,
            self.reconn_used,
        );
        self.phase = if delay.is_zero() {
            drop(add_link(self.handle, &self.cfg));
            Phase::WaitRoute(Instant::now() + self.link_timeout, true)
        } else {
            Phase::BackoffWait(Instant::now() + delay)
        };
    }

    fn reject(&mut self, id: i64, msg: &str) {
        self.stats.jobs_rejected += 1;
        self.reply_err(id, msg);
    }
    fn reply(&self, id: i64, a: Arg) {
        drop(leaf(
            "mesh:reply",
            &[Arg::Int(self.handle), Arg::Int(id), a],
        ));
    }
    fn reply_err(&self, id: i64, m: &str) {
        drop(leaf(
            "mesh:reply_error",
            &[Arg::Int(self.handle), Arg::Int(id), Arg::Str(m.to_owned())],
        ));
    }
    const fn next_id(&mut self) -> i64 {
        let id = self.req_seq;
        self.req_seq = self.req_seq.saturating_add(1);
        id
    }
}
