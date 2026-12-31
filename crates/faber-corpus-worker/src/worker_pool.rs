//! Bounded worker thread pool, config/capability validation, and `faber:mesh` helpers
//! backing [`crate::worker`].

use crate::protocol::{
    self, ArtifactContent, DrainNotice, PROTOCOL_VERSION, RegisterAck, RegisterRequest,
    TargetCapability, TargetJobRequest, TargetJobResponse, WorkerKind,
};
use crate::worker::{TargetChecker, TlsOptions, WorkerConnectConfig};
use faber_leaf::readiness::WaitNotifier;
use faber_leaf::{Arg, Reply};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub(crate) type CheckerMap = HashMap<String, (Arc<dyn TargetChecker>, TargetCapability)>;
pub(crate) type DoneItem = (i64, Option<TargetJobResponse>);
type PoolQueue = Arc<(Mutex<(VecDeque<ActiveJob>, bool)>, Condvar)>;

/// Build a passing [`TargetJobResponse`].
pub fn ok_response(job_id: &str, phase: &str, timing_ms: u64) -> TargetJobResponse {
    TargetJobResponse {
        ok: true,
        exit_code: Some(0),
        ..error_response(job_id, phase, "", timing_ms)
    }
}

/// Build a failing [`TargetJobResponse`] with diagnostics text.
pub fn error_response(
    job_id: &str,
    phase: &str,
    diagnostics: impl Into<String>,
    timing_ms: u64,
) -> TargetJobResponse {
    TargetJobResponse {
        job_id: job_id.to_owned(),
        ok: false,
        phase: phase.to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: diagnostics.into(),
        exit_code: None,
        stdout: Vec::new(),
        stderr: Vec::new(),
        files: Vec::new(),
        timing_ms,
    }
}

/// Build a structured refusal [`TargetJobResponse`].
pub fn refusal_response(
    job_id: &str,
    phase: &str,
    refusal_class: &str,
    refusal_feature: &str,
    diagnostics: impl Into<String>,
    timing_ms: u64,
) -> TargetJobResponse {
    TargetJobResponse {
        refusal_class: Some(refusal_class.to_owned()),
        refusal_feature: Some(refusal_feature.to_owned()),
        ..error_response(job_id, phase, diagnostics, timing_ms)
    }
}

/// Build a timeout [`TargetJobResponse`].
pub fn timeout_response(job_id: &str, timeout_ms: u64, timing_ms: u64) -> TargetJobResponse {
    error_response(
        job_id,
        "timeout",
        format!("job exceeded timeout_ms={timeout_ms}"),
        timing_ms,
    )
}

pub(crate) struct ActiveJob {
    pub(crate) in_id: i64,
    pub(crate) req: TargetJobRequest,
    pub(crate) checker: Arc<dyn TargetChecker>,
    pub(crate) started: Instant,
    pub(crate) cancelled: Arc<AtomicBool>,
}

pub(crate) struct Inflight {
    pub(crate) job_id: String,
    pub(crate) timeout_ms: u64,
    pub(crate) started: Instant,
    pub(crate) deadline: Option<Instant>,
    pub(crate) bytes: usize,
    pub(crate) cancelled: Arc<AtomicBool>,
    pub(crate) replied: bool,
}

pub(crate) struct JobPool {
    shared: PoolQueue,
    threads: Vec<JoinHandle<()>>,
}

impl JobPool {
    pub(crate) fn start(
        slots: usize,
        tx: &mpsc::Sender<DoneItem>,
        wake: &WaitNotifier,
    ) -> Result<Self, String> {
        let shared: PoolQueue = Arc::new((
            Mutex::new((VecDeque::<ActiveJob>::new(), false)),
            Condvar::new(),
        ));
        let mut threads = Vec::with_capacity(slots);
        for i in 0..slots {
            let (q, tx, wake) = (Arc::clone(&shared), tx.clone(), wake.clone());
            let h = thread::Builder::new()
                .name(format!("fch1-worker-{i}"))
                .spawn(move || worker_thread_loop(&q, &tx, &wake))
                .map_err(|e| format!("spawn worker thread {i}: {e}"))?;
            threads.push(h);
        }
        Ok(Self { shared, threads })
    }

    pub(crate) fn enqueue(&self, job: ActiveJob) -> Result<(), String> {
        let mut g = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
        if g.1 {
            return Err("worker pool shutting down".to_owned());
        }
        g.0.push_back(job);
        self.shared.1.notify_one();
        Ok(())
    }

    pub(crate) fn shutdown(mut self) {
        {
            let mut g = self.shared.0.lock().unwrap_or_else(PoisonError::into_inner);
            g.1 = true;
            for j in &g.0 {
                j.cancelled.store(true, Ordering::Release);
            }
            g.0.clear();
            self.shared.1.notify_all();
        }
        // WHY: detach instead of joining so a hung checker cannot block shutdown past DRAIN_JOBS.
        self.threads.clear();
    }
}

fn worker_thread_loop(q: &PoolQueue, tx: &mpsc::Sender<DoneItem>, wake: &WaitNotifier) {
    loop {
        let job = {
            let mut g = q.0.lock().unwrap_or_else(PoisonError::into_inner);
            while g.0.is_empty() && !g.1 {
                g = q.1.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
            g.0.pop_front()
        };
        let Some(job) = job else { break };
        let resp = (!job.cancelled.load(Ordering::Acquire)).then(|| {
            let mut r = job.checker.check(&job.req);
            if r.timing_ms == 0 {
                r.timing_ms = elapsed_ms(job.started);
            }
            r
        });
        drop(tx.send((job.in_id, resp)));
        if !wake.notify().is_accepted() {
            // Wait set already closed during shutdown.
        }
    }
}

/// Validate worker connection config before starting a mesh node.
///
/// # Errors
/// Returns an error when IDs, bounds, endpoints, or reconnect backoff values are invalid.
pub fn validate_config(cfg: &WorkerConnectConfig) -> Result<(), String> {
    protocol::validate_worker_id(&cfg.worker_id).map_err(|e| e.to_string())?;
    if cfg.slots == 0 || u32::try_from(cfg.slots).is_err() {
        return Err("slots must be within 1..=u32::MAX".to_owned());
    }
    if cfg.max_inflight_bytes == 0 || u64::try_from(cfg.max_inflight_bytes).is_err() {
        return Err("max_inflight_bytes must be within 1..=u64::MAX".to_owned());
    }
    if cfg.coord_endpoint.trim().is_empty() || cfg.listen_endpoint.trim().is_empty() {
        return Err("coord_endpoint and listen_endpoint must be non-empty".to_owned());
    }
    if cfg.node_id == cfg.coord_node_id {
        return Err("node_id must differ from coord_node_id".to_owned());
    }
    if !is_ws(&cfg.coord_endpoint) && cfg.node_id >= cfg.coord_node_id {
        return Err(
            "node_id must be < coord_node_id for unix://, tcp://, and tls:// dials".to_owned(),
        );
    }
    if cfg.reconnect_base_delay > cfg.reconnect_max_delay {
        return Err("reconnect_base_delay must be <= reconnect_max_delay".to_owned());
    }
    Ok(())
}

/// Compute exponential backoff delay for 1-based reconnect attempt `attempt`.
pub fn backoff_delay(base: Duration, max: Duration, attempt: u32) -> Duration {
    let shift = attempt.saturating_sub(1).min(16);
    let factor = 1u32 << shift;
    base.saturating_mul(factor).min(max)
}

pub(crate) fn probe_checkers(
    checkers: Vec<Box<dyn TargetChecker>>,
) -> Result<(Vec<TargetCapability>, CheckerMap), String> {
    let (mut caps, mut map) = (Vec::new(), HashMap::new());
    for checker in checkers {
        let probed = checker.capabilities();
        if probed.is_empty() {
            continue;
        }
        let shared: Arc<dyn TargetChecker> = Arc::from(checker);
        for cap in probed {
            cap.validate().map_err(|e| e.to_string())?;
            if map.contains_key(&cap.target) {
                return Err(format!(
                    "duplicate checker capability for target `{}`",
                    cap.target
                ));
            }
            map.insert(cap.target.clone(), (Arc::clone(&shared), cap.clone()));
            caps.push(cap);
        }
    }
    Ok((caps, map))
}

pub(crate) fn request_bytes(req: &TargetJobRequest) -> usize {
    let files = req
        .files
        .iter()
        .fold(0usize, |a, f| a.saturating_add(f.content.byte_len()));
    let stdin = req.stdin.as_ref().map_or(0, ArtifactContent::byte_len);
    files.saturating_add(stdin)
}

pub(crate) fn build_register_arg(
    cfg: &WorkerConnectConfig,
    route: &str,
    caps: &[TargetCapability],
) -> Result<Arg, String> {
    let reg = RegisterRequest {
        protocol_version: PROTOCOL_VERSION,
        worker_id: cfg.worker_id.clone(),
        node_id: cfg.node_id.to_string(),
        route: route.to_owned(),
        kind: WorkerKind::Target,
        slots: u32::try_from(cfg.slots).unwrap_or(u32::MAX),
        max_inflight_bytes: u64::try_from(cfg.max_inflight_bytes).unwrap_or(u64::MAX),
        capabilities: caps.to_vec(),
    };
    reg.encode_arg()
        .map_err(|e| format!("failed to encode RegisterRequest: {e}"))
}

pub(crate) fn build_drain_arg(worker_id: &str) -> Option<Arg> {
    DrainNotice {
        worker_id: worker_id.to_owned(),
        reason: "shutdown".to_owned(),
    }
    .encode_arg()
    .ok()
}

pub(crate) fn parse_register_ack(m: &[(String, Reply)]) -> Result<RegisterAck, String> {
    if !matches!(map_get(m, "ok"), Some(Reply::Bool(true))) {
        let e = map_str(m, "error").unwrap_or("unknown");
        return Err(e.to_owned());
    }
    map_get(m, "data")
        .ok_or_else(|| "missing ack data".to_owned())
        .and_then(|d| RegisterAck::decode_reply(d).map_err(|e| e.to_string()))
}

pub(crate) fn prepare_job(
    m: &[(String, Reply)],
    checkers: &CheckerMap,
    inflight_bytes: usize,
    max_inflight_bytes: usize,
) -> Result<(i64, ActiveJob, Inflight), (i64, String)> {
    let id = map_int(m, "in_id").ok_or((0, String::new()))?;
    let payload =
        map_get(m, "payload").ok_or_else(|| (id, "missing request payload".to_owned()))?;
    let req = TargetJobRequest::decode_reply(payload).map_err(|e| (id, e.to_string()))?;
    let (chk, cap) = checkers
        .get(&req.target)
        .ok_or_else(|| (id, format!("unknown target `{}`", req.target)))?;
    if !cap.tiers.contains(&req.tier) {
        return Err((
            id,
            format!(
                "unsupported tier `{}` for `{}`",
                req.tier.as_str(),
                req.target
            ),
        ));
    }
    let bytes = request_bytes(&req);
    if inflight_bytes.saturating_add(bytes) > max_inflight_bytes {
        return Err((id, "overloaded: max_inflight_bytes exceeded".to_owned()));
    }
    let (started, cancelled) = (Instant::now(), Arc::new(AtomicBool::new(false)));
    let deadline = (req.timeout_ms > 0)
        .then(|| started.checked_add(Duration::from_millis(req.timeout_ms)))
        .flatten();
    let job = ActiveJob {
        in_id: id,
        req: req.clone(),
        checker: Arc::clone(chk),
        started,
        cancelled: Arc::clone(&cancelled),
    };
    let inflight = Inflight {
        job_id: req.job_id,
        timeout_ms: req.timeout_ms,
        started,
        deadline,
        bytes,
        cancelled,
        replied: false,
    };
    Ok((id, job, inflight))
}

pub(crate) fn start_worker_node(cfg: &WorkerConnectConfig, route: &str) -> Result<i64, String> {
    let args = [
        Arg::Int(i64::from(cfg.node_id)),
        Arg::Str(cfg.listen_endpoint.clone()),
        Arg::Strs(vec![route.to_owned()]),
        enc_tls(cfg.tls.as_ref(), &cfg.listen_endpoint),
        enc_headers(&cfg.ws_headers, &cfg.listen_endpoint),
        Arg::Bool(false),
    ];
    match leaf("mesh:start_node", &args)? {
        Reply::Int(handle) => Ok(handle),
        _ => Err("mesh:start_node returned unexpected reply".to_owned()),
    }
}

pub(crate) fn add_link(h: i64, c: &WorkerConnectConfig) -> Result<(), String> {
    let args = [
        Arg::Int(h),
        Arg::Int(i64::from(c.coord_node_id)),
        Arg::Str(c.coord_endpoint.clone()),
        enc_tls(c.tls.as_ref(), &c.coord_endpoint),
        enc_headers(&c.ws_headers, &c.coord_endpoint),
    ];
    drop(leaf("mesh:add_link", &args)?);
    Ok(())
}

pub(crate) fn call_async(h: i64, req_id: i64, route: &str, p: Arg) -> Result<(), String> {
    let args = [Arg::Int(h), Arg::Int(req_id), Arg::Str(route.to_owned()), p];
    drop(leaf("mesh:call_async", &args)?);
    Ok(())
}

pub(crate) fn coord_ready(handle: i64, coord_node_id: u16, route: &str) -> bool {
    let Ok(Reply::Map(m)) = leaf("mesh:routes", &[Arg::Int(handle)]) else {
        return false;
    };
    let cid = i64::from(coord_node_id);
    let linked = matches!(
        map_get(&m, "links"),
        Some(Reply::List(ls)) if ls.iter().any(|v| matches!(v, Reply::Int(id) if *id == cid))
    );
    linked
        && matches!(
            map_get(&m, "routes"),
            Some(Reply::List(rs)) if rs.iter().any(|r| {
                matches!(r, Reply::Map(row) if map_str(row, "route") == Some(route))
            })
        )
}

pub(crate) fn leaf(r: &'static str, args: &[Arg]) -> Result<Reply, String> {
    faber_leaf::serve(r, args)
        .ok_or_else(|| format!("missing leaf route {r}"))?
        .map_err(|e| e.to_string())
}

pub(crate) fn elapsed_ms(s: Instant) -> u64 {
    u64::try_from(s.elapsed().as_millis()).unwrap_or(u64::MAX)
}

pub(crate) fn map_get<'a>(m: &'a [(String, Reply)], k: &str) -> Option<&'a Reply> {
    m.iter().find(|(n, _)| n == k).map(|(_, v)| v)
}

pub(crate) fn map_str<'a>(m: &'a [(String, Reply)], k: &str) -> Option<&'a str> {
    match map_get(m, k) {
        Some(Reply::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

pub(crate) fn map_int(m: &[(String, Reply)], k: &str) -> Option<i64> {
    match map_get(m, k) {
        Some(Reply::Int(v)) => Some(*v),
        _ => None,
    }
}

pub(crate) fn is_ws(ep: &str) -> bool {
    ep.starts_with("ws://") || ep.starts_with("wss://")
}

fn enc_tls(tls: Option<&TlsOptions>, ep: &str) -> Arg {
    let (Some(o), true) = (tls, ep.starts_with("tls://") || ep.starts_with("wss://")) else {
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

fn enc_headers(h: &BTreeMap<String, String>, ep: &str) -> Arg {
    if h.is_empty() || !is_ws(ep) {
        Arg::Nil
    } else {
        Arg::Map(
            h.iter()
                .map(|(k, v)| (k.clone(), Arg::Str(v.clone())))
                .collect(),
        )
    }
}
