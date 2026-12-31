//! Bounded, deterministic virtual-item scheduler for the FCH1 mesh-reactor corpus runner.
//!
//! Orchestrates two-stage dispatch (`Compile` -> `Target`) within a fixed active-case window,
//! enforces per-worker slot and byte-credit flow control under FCH1's 16 MiB hard drop ceiling,
//! balances load across worker replicas by unique route, handles timeouts/drains/crashes with
//! bounded retries, and streams ordered contiguous-prefix JSONL via [`OrderedJsonlBuffer`].

#[cfg(test)]
#[path = "scheduler_test.rs"]
mod scheduler_test;

use super::jsonl_stream::OrderedJsonlBuffer;
use super::judge::{
    CaseStatus, CaseVerdict, TargetSummary, judge_pre_judged, judge_target_response,
};
use super::protocol::{
    ArtifactContent, CompileCaseRequest, CompileCaseResponse, MAX_WIRE_PAYLOAD_BYTES,
    RegisterRequest, TargetCapability, TargetJobRequest, TargetJobResponse, Tier, WorkerKind,
};
use crate::commands::corpus::RefusalClass;
use crate::commands::corpus::fixture::{Fixture, normalize_section_stdin};
use crate::commands::corpus::manifest::{ManifestCase, ResolvedOutcome, TargetContract};
use radix::module::driver::SectionFormat;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};

/// Conservative per-worker outbound byte credit cap below FCH1's 16 MiB hard link drop limit.
pub(crate) const DEFAULT_MAX_INFLIGHT_BYTES: u64 = 4 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_RETRIES: u32 = 2;
pub(crate) const DEFAULT_JOB_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Debug)]
pub(crate) struct SchedulerConfig {
    pub(crate) tier: Tier,
    pub(crate) targets: Vec<String>,
    pub(crate) max_active_cases: usize,
    pub(crate) max_inflight_bytes_per_worker: u64,
    pub(crate) max_retries: u32,
    pub(crate) compile_timeout: Duration,
    pub(crate) target_timeout: Duration,
}

impl SchedulerConfig {
    #[must_use]
    pub(crate) fn default_for(tier: Tier, targets: Vec<String>, compile_workers: usize) -> Self {
        Self {
            tier,
            targets,
            max_active_cases: compile_workers.max(1).saturating_mul(4),
            max_inflight_bytes_per_worker: DEFAULT_MAX_INFLIGHT_BYTES,
            max_retries: DEFAULT_MAX_RETRIES,
            compile_timeout: DEFAULT_JOB_TIMEOUT,
            target_timeout: DEFAULT_JOB_TIMEOUT,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SchedulerAction {
    DispatchCompile {
        req_id: u64,
        worker_route: String,
        worker_id: String,
        case_index: usize,
        request: CompileCaseRequest,
    },
    DispatchTarget {
        req_id: u64,
        worker_route: String,
        worker_id: String,
        case_index: usize,
        target: String,
        request: TargetJobRequest,
    },
    CancelCall {
        req_id: u64,
        worker_id: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SchedulerTelemetry {
    pub(crate) peak_active_cases: usize,
    pub(crate) compile_dispatches: u64,
    pub(crate) target_dispatches: u64,
    pub(crate) retries: u64,
    pub(crate) timeouts: u64,
    pub(crate) worker_losses: u64,
    pub(crate) interrupted_jobs: u64,
    pub(crate) exhausted_retries: u64,
    pub(crate) late_replies: u64,
    pub(crate) unavailable_refusals: u64,
    pub(crate) frontend_analyses: u64,
    pub(crate) shared_mir_lowerings: u64,
    pub(crate) cache_hits: u64,
}

#[derive(Clone, Debug)]
struct WorkerState {
    worker_id: String,
    route: String,
    kind: WorkerKind,
    slots: u32,
    max_inflight_bytes: u64,
    capabilities: Vec<TargetCapability>,
    inflight_slots: u32,
    inflight_bytes: u64,
    draining: bool,
    total_dispatched: u64,
}

impl WorkerState {
    fn cap_for(&self, target: &str, tier: Tier) -> Option<&TargetCapability> {
        (self.kind == WorkerKind::Target)
            .then(|| {
                self.capabilities
                    .iter()
                    .find(|c| c.target == target && c.tiers.contains(&tier))
            })
            .flatten()
    }

    fn can_admit(&self, bytes: u64, cap: u64) -> bool {
        if self.draining
            || self.inflight_slots >= self.slots
            || bytes > MAX_WIRE_PAYLOAD_BYTES as u64
        {
            return false;
        }
        // Admit one valid job on an idle link so packages > 4 MiB never deadlock.
        if self.inflight_slots == 0 {
            return true;
        }
        self.inflight_bytes.saturating_add(bytes)
            <= self
                .max_inflight_bytes
                .min(cap)
                .min(DEFAULT_MAX_INFLIGHT_BYTES)
    }
}

struct ActiveCase {
    awaiting: BTreeSet<String>,
    inflight: BTreeSet<String>,
    verdicts: Vec<CaseVerdict>,
    compiling: bool,
}

struct PendingTarget {
    case_index: usize,
    target: String,
    request: TargetJobRequest,
    bytes: u64,
    attempts: u32,
}

struct InflightJob {
    worker_id: String,
    bytes: u64,
    deadline: Instant,
    attempts: u32,
    kind: InflightKind,
}

enum InflightKind {
    Compile {
        case_index: usize,
        targets: Vec<String>,
    },
    Target {
        case_index: usize,
        target: String,
        request: TargetJobRequest,
    },
}

/// Pure, I/O-free two-stage scheduler driving `MixedWaitOwner` in the mesh coordinator.
pub(crate) struct MeshScheduler {
    config: SchedulerConfig,
    cases: Vec<ManifestCase>,
    next_admit: usize,
    active: BTreeMap<usize, ActiveCase>,
    pending_compiles: VecDeque<(usize, Vec<String>, u32)>,
    pending_targets: VecDeque<PendingTarget>,
    inflight: BTreeMap<u64, InflightJob>,
    workers: BTreeMap<String, WorkerState>,
    seen_targets: BTreeSet<String>,
    seen_compiler: bool,
    discovery_done: bool,
    next_req_id: u64,
    stream: OrderedJsonlBuffer,
    outbox: Vec<CaseVerdict>,
    telemetry: SchedulerTelemetry,
}

impl MeshScheduler {
    #[must_use]
    pub(crate) fn new(cases: Vec<ManifestCase>, mut config: SchedulerConfig) -> Self {
        config.max_active_cases = config.max_active_cases.max(1);
        config.max_inflight_bytes_per_worker = config
            .max_inflight_bytes_per_worker
            .clamp(1, DEFAULT_MAX_INFLIGHT_BYTES);
        let stream = OrderedJsonlBuffer::new(cases.len(), config.targets.clone(), config.tier);
        Self {
            config,
            cases,
            next_admit: 0,
            active: BTreeMap::new(),
            pending_compiles: VecDeque::new(),
            pending_targets: VecDeque::new(),
            inflight: BTreeMap::new(),
            workers: BTreeMap::new(),
            seen_targets: BTreeSet::new(),
            seen_compiler: false,
            discovery_done: false,
            next_req_id: 1,
            stream,
            outbox: Vec::new(),
            telemetry: SchedulerTelemetry::default(),
        }
    }

    pub(crate) fn on_worker_registered(&mut self, reg: RegisterRequest) {
        if reg.kind == WorkerKind::Compile {
            self.seen_compiler = true;
        } else {
            let tier = self.config.tier;
            self.seen_targets.extend(
                reg.capabilities
                    .iter()
                    .filter(|c| c.tiers.contains(&tier))
                    .map(|c| c.target.clone()),
            );
        }
        let id = reg.worker_id.clone();
        let w = WorkerState {
            worker_id: reg.worker_id,
            route: reg.route,
            kind: reg.kind,
            slots: reg.slots.max(1),
            max_inflight_bytes: reg.max_inflight_bytes.max(1),
            capabilities: reg.capabilities,
            inflight_slots: 0,
            inflight_bytes: 0,
            draining: false,
            total_dispatched: 0,
        };
        self.workers.insert(id, w);
    }

    pub(crate) fn on_worker_draining(&mut self, id: &str) {
        if let Some(w) = self.workers.get_mut(id) {
            w.draining = true;
        }
    }

    pub(crate) fn on_worker_disconnected(&mut self, id: &str) {
        if self.workers.remove(id).is_none() {
            return;
        }
        self.telemetry.worker_losses += 1;
        let ids: Vec<u64> = self
            .inflight
            .iter()
            .filter_map(|(&k, j)| (j.worker_id == id).then_some(k))
            .collect();
        for k in ids {
            if let Some(job) = self.inflight.remove(&k) {
                self.telemetry.interrupted_jobs += 1;
                self.retry_or_fail(job, format!("worker `{id}` disconnected"));
            }
        }
        self.resolve_unavailable();
    }

    pub(crate) fn mark_worker_discovery_complete(&mut self) {
        self.discovery_done = true;
        self.resolve_unavailable();
    }

    pub(crate) fn set_discovery_pending(&mut self) {
        self.discovery_done = false;
    }

    #[must_use]
    pub(crate) fn inflight_worker_id(&self, req_id: u64) -> Option<String> {
        self.inflight.get(&req_id).map(|j| j.worker_id.clone())
    }

    pub(crate) fn poll_actions(&mut self, now: Instant) -> Vec<SchedulerAction> {
        self.admit_cases();
        self.resolve_unavailable();
        let mut out = Vec::new();
        self.dispatch_compiles(now, &mut out);
        self.dispatch_targets(now, &mut out);
        out
    }

    pub(crate) fn on_compile_complete(&mut self, req_id: u64, resp: CompileCaseResponse) {
        let Some(InflightJob {
            kind: InflightKind::Compile { case_index, .. },
            ..
        }) = self.take_inflight(req_id)
        else {
            self.telemetry.late_replies += 1;
            return;
        };
        self.telemetry.frontend_analyses += resp.frontend_analyses;
        self.telemetry.shared_mir_lowerings += resp.shared_mir_lowerings;
        self.telemetry.cache_hits += u64::from(resp.cache_hit);
        let Some(case) = self.cases.get(case_index) else {
            return;
        };
        let tier = self.config.tier;
        let Some(a) = self.active.get_mut(&case_index) else {
            return;
        };
        a.compiling = false;
        for out in &resp.outcomes {
            if a.awaiting.remove(&out.target)
                && let Some(c) = case.targets.get(&out.target)
            {
                a.verdicts.push(judge_pre_judged(
                    &case.id,
                    case.fingerprint.as_deref(),
                    c,
                    tier,
                    out,
                ));
            }
        }
        for set in resp.artifacts {
            let Some(c) = a
                .awaiting
                .remove(&set.target)
                .then(|| case.targets.get(&set.target))
                .flatten()
            else {
                continue;
            };
            let request = TargetJobRequest {
                job_id: format!("t-{case_index}-{}", set.target),
                case_id: case.id.clone(),
                target: set.target.clone(),
                tier,
                entry: set.entry,
                files: set.files,
                args: c.resolve_args(None),
                stdin: encode_stdin(c.stdin.as_ref()),
                timeout_ms: u64::try_from(eff_timeout(c, self.config.target_timeout).as_millis())
                    .unwrap_or(u64::MAX),
            };
            let bytes = target_bytes(&request);
            if bytes > MAX_WIRE_PAYLOAD_BYTES as u64 {
                a.verdicts.push(mk_v(
                    case,
                    &set.target,
                    tier,
                    CaseStatus::Fail,
                    "dispatch",
                    None,
                    format!("target request exceeds wire limit ({bytes} bytes)"),
                ));
            } else {
                a.inflight.insert(set.target.clone());
                self.pending_targets.push_back(PendingTarget {
                    case_index,
                    target: set.target,
                    request,
                    bytes,
                    attempts: 0,
                });
            }
        }
        for t in std::mem::take(&mut a.awaiting) {
            a.verdicts.push(mk_v(
                case,
                &t,
                tier,
                CaseStatus::Fail,
                "compile",
                None,
                "compile worker returned neither outcome nor artifact".to_owned(),
            ));
        }
        self.finalize_if_ready(case_index);
        self.resolve_unavailable();
    }

    pub(crate) fn on_compile_failed(&mut self, id: u64, msg: String) {
        self.fail_inflight(id, msg);
    }
    pub(crate) fn on_target_failed(&mut self, id: u64, msg: String) {
        self.fail_inflight(id, msg);
    }

    pub(crate) fn on_target_complete(&mut self, req_id: u64, resp: TargetJobResponse) {
        let Some(InflightJob {
            kind: InflightKind::Target {
                case_index, target, ..
            },
            ..
        }) = self.take_inflight(req_id)
        else {
            self.telemetry.late_replies += 1;
            return;
        };
        let Some(case) = self.cases.get(case_index) else {
            return;
        };
        let Some(c) = case.targets.get(&target) else {
            return;
        };
        let v = judge_target_response(
            &case.id,
            case.fingerprint.as_deref(),
            c,
            self.config.tier,
            &resp,
        );
        if let Some(a) = self.active.get_mut(&case_index) {
            a.inflight.remove(&target);
            a.verdicts.push(v);
        }
        self.finalize_if_ready(case_index);
    }

    #[must_use]
    pub(crate) fn next_deadline(&self) -> Option<Instant> {
        self.inflight.values().map(|j| j.deadline).min()
    }

    pub(crate) fn drain_expired(&mut self, now: Instant) -> Vec<SchedulerAction> {
        let expired: Vec<u64> = self
            .inflight
            .iter()
            .filter_map(|(&id, j)| (j.deadline <= now).then_some(id))
            .collect();
        let mut out = Vec::new();
        for req_id in expired {
            if let Some(job) = self.take_inflight(req_id) {
                self.telemetry.timeouts += 1;
                let (wid, att) = (job.worker_id.clone(), job.attempts);
                out.push(SchedulerAction::CancelCall {
                    req_id,
                    worker_id: wid.clone(),
                });
                self.retry_or_fail(
                    job,
                    format!("job timed out on worker `{wid}` after {att} attempt(s)"),
                );
            }
        }
        out
    }

    pub(crate) fn on_tick(&mut self, now: Instant) -> Vec<SchedulerAction> {
        let mut out = self.drain_expired(now);
        out.extend(self.poll_actions(now));
        out
    }

    pub(crate) fn drain_verdicts(&mut self) -> Vec<CaseVerdict> {
        std::mem::take(&mut self.outbox)
    }
    pub(crate) fn take_summaries(&mut self) -> Vec<TargetSummary> {
        self.stream.take_summaries()
    }
    #[must_use]
    pub(crate) fn is_done(&self) -> bool {
        self.next_admit >= self.cases.len()
            && self.active.is_empty()
            && self.pending_compiles.is_empty()
            && self.pending_targets.is_empty()
            && self.inflight.is_empty()
            && self.stream.is_complete()
    }
    #[must_use]
    pub(crate) fn active_case_count(&self) -> usize {
        self.active.len()
    }
    #[must_use]
    pub(crate) fn telemetry(&self) -> &SchedulerTelemetry {
        &self.telemetry
    }
    #[must_use]
    pub(crate) fn worker_inflight_bytes(&self, id: &str) -> u64 {
        self.workers.get(id).map_or(0, |w| w.inflight_bytes)
    }
    #[must_use]
    pub(crate) fn worker_inflight_slots(&self, id: &str) -> u32 {
        self.workers.get(id).map_or(0, |w| w.inflight_slots)
    }
    #[must_use]
    pub(crate) fn worker_total_dispatched(&self, id: &str) -> u64 {
        self.workers.get(id).map_or(0, |w| w.total_dispatched)
    }
    #[must_use]
    pub(crate) fn buffered_case_count(&self) -> usize {
        self.stream.buffered_case_count()
    }

    fn admit_cases(&mut self) {
        let tier = self.config.tier;
        while self.active.len() < self.config.max_active_cases && self.next_admit < self.cases.len()
        {
            let idx = self.next_admit;
            self.next_admit += 1;
            let case = &self.cases[idx];
            let (mut verdicts, mut awaiting, mut targets) =
                (Vec::new(), BTreeSet::new(), Vec::new());
            for t in &self.config.targets {
                let Some(c) = case.targets.get(t) else {
                    continue;
                };
                if matches!(c.outcome, ResolvedOutcome::NotApplicable) {
                    verdicts.push(mk_v(
                        case,
                        t,
                        tier,
                        CaseStatus::NotApplicable,
                        "discover",
                        None,
                        c.reason.clone().unwrap_or_default(),
                    ));
                } else {
                    awaiting.insert(t.clone());
                    targets.push(t.clone());
                }
            }
            let compiling = !targets.is_empty();
            self.active.insert(
                idx,
                ActiveCase {
                    awaiting,
                    inflight: BTreeSet::new(),
                    verdicts,
                    compiling: false,
                },
            );
            self.telemetry.peak_active_cases =
                self.telemetry.peak_active_cases.max(self.active.len());
            if compiling {
                self.pending_compiles.push_back((idx, targets, 0));
            } else {
                self.finalize_if_ready(idx);
            }
        }
    }

    fn dispatch_compiles(&mut self, now: Instant, out: &mut Vec<SchedulerAction>) {
        while let Some((idx, targets, _)) = self.pending_compiles.front() {
            let Some(case) = self.cases.get(*idx) else {
                drop(self.pending_compiles.pop_front());
                continue;
            };
            let req_id = self.next_req_id;
            let request = CompileCaseRequest {
                job_id: format!("c-{idx}-{req_id}"),
                case_id: case.id.clone(),
                input_path: case.input.to_string_lossy().into_owned(),
                targets: targets.clone(),
                tier: self.config.tier,
                timeout_ms: u64::try_from(self.config.compile_timeout.as_millis())
                    .unwrap_or(u64::MAX),
            };
            let bytes = compile_bytes(&request);
            let Some(wid) = self.pick_worker(None, bytes) else {
                break;
            };
            let Some((case_index, targets, attempts)) = self.pending_compiles.pop_front() else {
                break;
            };
            let worker_route = self.charge(&wid, bytes);
            self.next_req_id += 1;
            self.telemetry.compile_dispatches += 1;
            if let Some(a) = self.active.get_mut(&case_index) {
                a.compiling = true;
            }
            self.inflight.insert(
                req_id,
                InflightJob {
                    worker_id: wid.clone(),
                    bytes,
                    deadline: now + self.config.compile_timeout,
                    attempts: attempts + 1,
                    kind: InflightKind::Compile {
                        case_index,
                        targets,
                    },
                },
            );
            out.push(SchedulerAction::DispatchCompile {
                req_id,
                worker_route,
                worker_id: wid,
                case_index,
                request,
            });
        }
    }

    fn dispatch_targets(&mut self, now: Instant, out: &mut Vec<SchedulerAction>) {
        let mut deferred = VecDeque::new();
        while let Some(job) = self.pending_targets.pop_front() {
            let Some(wid) = self.pick_worker(Some(&job.target), job.bytes) else {
                deferred.push_back(job);
                continue;
            };
            let req_id = self.next_req_id;
            self.next_req_id += 1;
            let timeout = self
                .cases
                .get(job.case_index)
                .and_then(|c| c.targets.get(&job.target))
                .map_or(self.config.target_timeout, |c| {
                    eff_timeout(c, self.config.target_timeout)
                });
            let worker_route = self.charge(&wid, job.bytes);
            self.telemetry.target_dispatches += 1;
            let req = job.request;
            self.inflight.insert(
                req_id,
                InflightJob {
                    worker_id: wid.clone(),
                    bytes: job.bytes,
                    deadline: now + timeout,
                    attempts: job.attempts + 1,
                    kind: InflightKind::Target {
                        case_index: job.case_index,
                        target: job.target.clone(),
                        request: req.clone(),
                    },
                },
            );
            out.push(SchedulerAction::DispatchTarget {
                req_id,
                worker_route,
                worker_id: wid,
                case_index: job.case_index,
                target: job.target,
                request: req,
            });
        }
        self.pending_targets = deferred;
    }

    fn charge(&mut self, id: &str, bytes: u64) -> String {
        let Some(w) = self.workers.get_mut(id) else {
            return String::new();
        };
        w.inflight_slots += 1;
        w.inflight_bytes = w.inflight_bytes.saturating_add(bytes);
        w.total_dispatched += 1;
        w.route.clone()
    }

    fn pick_worker(&self, target: Option<&str>, bytes: u64) -> Option<String> {
        let (cap, tier) = (self.config.max_inflight_bytes_per_worker, self.config.tier);
        self.workers
            .values()
            .filter(|w| {
                w.can_admit(bytes, cap)
                    && match target {
                        None => w.kind == WorkerKind::Compile,
                        Some(t) => w
                            .cap_for(t, tier)
                            .is_some_and(|c| bytes <= c.max_payload_bytes),
                    }
            })
            .min_by(|a, b| {
                let l = u64::from(a.inflight_slots).saturating_mul(u64::from(b.slots));
                let r = u64::from(b.inflight_slots).saturating_mul(u64::from(a.slots));
                l.cmp(&r)
                    .then_with(|| a.inflight_bytes.cmp(&b.inflight_bytes))
                    .then_with(|| a.worker_id.cmp(&b.worker_id))
            })
            .map(|w| w.worker_id.clone())
    }

    fn resolve_unavailable(&mut self) {
        if !self.discovery_done {
            return;
        }
        if !self
            .workers
            .values()
            .any(|w| w.kind == WorkerKind::Compile && !w.draining)
        {
            let unavail = !self.seen_compiler;
            let msg = if unavail {
                "no compile worker registered"
            } else {
                "no healthy compile worker remains"
            };
            for (idx, targets, _) in self.pending_compiles.drain(..).collect::<Vec<_>>() {
                self.finish_compile(idx, &targets, msg, unavail);
            }
        }
        let tier = self.config.tier;
        let mut kept = VecDeque::new();
        while let Some(job) = self.pending_targets.pop_front() {
            let matching = self
                .workers
                .values()
                .filter(|w| !w.draining)
                .filter_map(|w| w.cap_for(&job.target, tier));
            let (mut any, mut fits) = (false, false);
            for cap in matching {
                any = true;
                fits |= job.bytes <= cap.max_payload_bytes;
            }
            if fits {
                kept.push_back(job);
            } else if any {
                self.finish_target(
                    job.case_index,
                    &job.target,
                    CaseStatus::Fail,
                    None,
                    format!(
                        "target `{}` payload ({} bytes) exceeds worker max_payload_bytes",
                        job.target, job.bytes
                    ),
                );
            } else if self.seen_targets.contains(&job.target) {
                self.finish_target(
                    job.case_index,
                    &job.target,
                    CaseStatus::Fail,
                    None,
                    format!("no healthy worker remains for target `{}`", job.target),
                );
            } else {
                self.telemetry.unavailable_refusals += 1;
                self.finish_target(
                    job.case_index,
                    &job.target,
                    CaseStatus::Refused,
                    Some((RefusalClass::Never, "unavailable")),
                    format!(
                        "no worker registered for target `{}` at tier `{}`",
                        job.target,
                        tier.as_str()
                    ),
                );
            }
        }
        self.pending_targets = kept;
    }

    fn fail_inflight(&mut self, req_id: u64, reason: String) {
        match self.take_inflight(req_id) {
            Some(job) => self.retry_or_fail(job, reason),
            None => self.telemetry.late_replies += 1,
        }
    }

    fn retry_or_fail(&mut self, job: InflightJob, reason: String) {
        let retry = job.attempts <= self.config.max_retries;
        match job.kind {
            InflightKind::Compile {
                case_index,
                targets,
            } if retry => {
                self.telemetry.retries += 1;
                if let Some(a) = self.active.get_mut(&case_index) {
                    a.compiling = false;
                }
                self.pending_compiles
                    .push_front((case_index, targets, job.attempts));
            }
            InflightKind::Compile {
                case_index,
                targets,
            } => {
                self.telemetry.exhausted_retries += 1;
                self.finish_compile(case_index, &targets, &reason, false);
            }
            InflightKind::Target {
                case_index,
                target,
                request,
            } if retry => {
                self.telemetry.retries += 1;
                self.pending_targets.push_front(PendingTarget {
                    case_index,
                    target,
                    request,
                    bytes: job.bytes,
                    attempts: job.attempts,
                });
            }
            InflightKind::Target {
                case_index, target, ..
            } => {
                self.telemetry.exhausted_retries += 1;
                self.finish_target(case_index, &target, CaseStatus::Fail, None, reason);
            }
        }
    }

    fn finish_compile(&mut self, idx: usize, targets: &[String], reason: &str, unavail: bool) {
        let Some(case) = self.cases.get(idx) else {
            return;
        };
        if let Some(a) = self.active.get_mut(&idx) {
            a.compiling = false;
            for t in targets.iter().filter(|t| a.awaiting.remove(*t)) {
                let (st, rf) = if unavail {
                    self.telemetry.unavailable_refusals += 1;
                    (
                        CaseStatus::Refused,
                        Some((RefusalClass::Never, "unavailable")),
                    )
                } else {
                    (CaseStatus::Fail, None)
                };
                a.verdicts.push(mk_v(
                    case,
                    t,
                    self.config.tier,
                    st,
                    "compile",
                    rf,
                    reason.to_owned(),
                ));
            }
        }
        self.finalize_if_ready(idx);
    }

    fn finish_target(
        &mut self,
        idx: usize,
        target: &str,
        st: CaseStatus,
        rf: Option<(RefusalClass, &str)>,
        reason: String,
    ) {
        let Some(case) = self.cases.get(idx) else {
            return;
        };
        if let Some(a) = self.active.get_mut(&idx) {
            a.inflight.remove(target);
            a.verdicts.push(mk_v(
                case,
                target,
                self.config.tier,
                st,
                "dispatch",
                rf,
                reason,
            ));
        }
        self.finalize_if_ready(idx);
    }

    fn finalize_if_ready(&mut self, idx: usize) {
        let ready = self
            .active
            .get(&idx)
            .is_some_and(|a| !a.compiling && a.awaiting.is_empty() && a.inflight.is_empty());
        if ready && let Some(a) = self.active.remove(&idx) {
            self.outbox.extend(self.stream.record_case(idx, a.verdicts));
        }
    }

    fn take_inflight(&mut self, id: u64) -> Option<InflightJob> {
        let job = self.inflight.remove(&id)?;
        if let Some(w) = self.workers.get_mut(&job.worker_id) {
            w.inflight_slots = w.inflight_slots.saturating_sub(1);
            w.inflight_bytes = w.inflight_bytes.saturating_sub(job.bytes);
        }
        Some(job)
    }
}

fn eff_timeout(c: &TargetContract, default: Duration) -> Duration {
    if c.run_timeout.is_zero() {
        default
    } else {
        c.run_timeout.min(default)
    }
}

fn compile_bytes(r: &CompileCaseRequest) -> u64 {
    let n = r
        .targets
        .iter()
        .fold(128usize, |a, t| a.saturating_add(t.len().saturating_add(8)));
    u64::try_from(
        n.saturating_add(r.job_id.len())
            .saturating_add(r.case_id.len())
            .saturating_add(r.input_path.len()),
    )
    .unwrap_or(u64::MAX)
}

fn target_bytes(r: &TargetJobRequest) -> u64 {
    let n = 128usize
        .saturating_add(r.job_id.len())
        .saturating_add(r.case_id.len())
        .saturating_add(r.target.len())
        .saturating_add(r.entry.len());
    let n = r.args.iter().fold(n, |a, s| a.saturating_add(s.len()));
    let n = r
        .stdin
        .as_ref()
        .map_or(n, |c| n.saturating_add(c.byte_len()));
    u64::try_from(r.files.iter().fold(n, |a, f| {
        a.saturating_add(f.path.len())
            .saturating_add(f.content.byte_len())
    }))
    .unwrap_or(u64::MAX)
}

fn encode_stdin(fixture: Option<&Fixture>) -> Option<ArtifactContent> {
    fixture.map(|f| match f.format {
        SectionFormat::Base64 => ArtifactContent::Bytes(f.bytes.clone()),
        SectionFormat::Text | SectionFormat::Json | SectionFormat::Jsonl => {
            ArtifactContent::Text(normalize_section_stdin(&String::from_utf8_lossy(&f.bytes)))
        }
    })
}

fn mk_v(
    case: &ManifestCase,
    target: &str,
    tier: Tier,
    status: CaseStatus,
    phase: &str,
    refusal: Option<(RefusalClass, &str)>,
    reason: String,
) -> CaseVerdict {
    CaseVerdict {
        case_id: case.id.clone(),
        target: target.to_owned(),
        tier,
        status,
        phase: phase.to_owned(),
        fingerprint: case.fingerprint.clone(),
        reason: (!reason.is_empty()).then_some(reason),
        refusal: refusal.map(|(c, _)| c),
        refusal_feature: refusal.map(|(_, f)| f.to_owned()),
        timing_ms: 0,
    }
}
