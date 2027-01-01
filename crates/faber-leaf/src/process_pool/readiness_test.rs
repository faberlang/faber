use super::*;
use crate::reactor_wake::{CommandSender, wake_channel};
use crate::readiness::{
    ReadyEvent, SourceId, SubscriptionLease, WaitSet, WaitStatus, WakeReason, WakeSignal,
};
use crate::{Arg, TEST_LOCK, process, serve};
use std::sync::{Arc, Condvar, Mutex};

const POOL_SOURCE: SourceId = SourceId(401);

struct EngineHarness {
    engine: PoolEngine,
    cmd_sender: CommandSender<PoolCmd>,
    cmd_rx: CommandReceiver<PoolCmd>,
    wake_registered: bool,
    events: Arc<(Mutex<EventQueue>, Condvar)>,
}

impl EngineHarness {
    fn new() -> Self {
        let (cmd_sender, cmd_rx) = wake_channel::<PoolCmd>().unwrap();
        let wake_rx = cmd_rx.read_fd().unwrap();
        let events = Arc::new((Mutex::new(EventQueue::new()), Condvar::new()));
        let engine = PoolEngine::new(wake_rx, Arc::clone(&events)).unwrap();
        Self {
            engine,
            cmd_sender,
            cmd_rx,
            wake_registered: true,
            events,
        }
    }

    fn lock_events(&self) -> std::sync::MutexGuard<'_, EventQueue> {
        self.events
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn drain_events(&self) -> Vec<Reply> {
        self.lock_events().pop_batch(4096)
    }

    fn subscribe(&self, mode: SubscriptionMode, target: WakeTarget) -> RegisterStatus {
        self.lock_events().subscribe(mode, target)
    }

    fn rearm(&self, lease: SubscriptionLease) -> RearmStatus {
        self.lock_events().rearm(lease)
    }

    fn cancel(&self, lease: SubscriptionLease) -> bool {
        self.lock_events().cancel(lease)
    }

    fn readiness_stats(&self) -> HubStats {
        self.lock_events().readiness_stats()
    }

    fn spawn(&mut self, id: &str, argv: &[&str], ring_bytes: usize) -> Reply {
        self.engine
            .spawn_proc(SpawnSpec {
                id: id.to_owned(),
                spec_hash: "readiness-test".to_owned(),
                argv: argv.iter().map(|s| (*s).to_owned()).collect(),
                cwd: None,
                env: Vec::new(),
                timeout_ms: 30_000,
                ring_bytes,
                tombstone_ms: 300_000,
                log_path: None,
                replace_exited: true,
            })
            .unwrap()
    }

    fn release_barrier(&mut self, id: &str, line: &str) {
        let slot = *self.engine.id_to_slot.get(id).unwrap();
        let proc = self.engine.procs.get_mut(&slot).unwrap();
        proc.stdin_queue.extend(line.as_bytes());
        proc.stdin_eof = true;
        self.engine.flush_stdin(slot);
    }

    fn poll_once(&mut self, timeout_ms: Option<u64>) {
        let mut os_events = Vec::with_capacity(64);
        if self
            .engine
            .reactor
            .wait(&mut os_events, timeout_ms)
            .is_err()
        {
            return;
        }
        let mut saw_wake = false;
        let mut saw_sigchld = false;
        for ev in &os_events {
            if ev.token == TOKEN_WAKE {
                saw_wake = true;
                continue;
            }
            if ev.token == TOKEN_SIGCHLD {
                saw_sigchld = true;
                continue;
            }
            let (kind, slot) = split_token(ev.token);
            match kind {
                KIND_STDOUT => self.engine.drain_pipe(slot, false, false),
                KIND_STDERR => self.engine.drain_pipe(slot, true, false),
                KIND_STDIN => self.engine.flush_stdin(slot),
                KIND_PROC_EXIT => {
                    self.engine.pending_reap.insert(slot);
                    saw_sigchld = true;
                }
                _ => {}
            }
        }
        if saw_wake {
            let outcome = self.cmd_rx.drain_commands(true, |cmd| {
                self.engine.handle_cmd(cmd);
            });
            if outcome == DrainOutcome::WakePipeClosed
                && self.wake_registered
                && let Some(fd) = self.cmd_rx.read_fd()
            {
                self.engine.reactor.del_read(fd);
                self.wake_registered = false;
            }
        }
        if saw_sigchld {
            self.engine.reap_pending(Instant::now());
        }
    }

    fn ack(&mut self, id: &str) -> Result<i64, String> {
        let Some(&slot) = self.engine.id_to_slot.get(id) else {
            return Err(format!("unknown process: {id}"));
        };
        let exit_code = match self.engine.procs.get(&slot).map(|p| &p.state) {
            Some(ProcState::Exited { exit_code, .. }) => *exit_code,
            Some(_) => return Err(format!("still_running: {id}")),
            None => return Err(format!("unknown process: {id}")),
        };
        drop(self.engine.retire_slot(slot));
        Ok(exit_code)
    }

    fn assert_clean_engine(&self) {
        assert!(self.engine.procs.is_empty(), "procs leaked");
        assert!(self.engine.id_to_slot.is_empty(), "id_to_slot leaked");
        assert!(self.engine.pending_reap.is_empty(), "pending_reap leaked");
        assert!(self.engine.deadlines.is_empty(), "deadlines leaked");
        assert_eq!(self.engine.deadlines.heap_len(), 0, "deadline heap leaked");
        assert!(self.lock_events().is_empty(), "events leaked");
        let stats = self.readiness_stats();
        assert_eq!(stats.active, 0, "hub active waiters leaked");
        assert_eq!(stats.armed, 0, "hub armed waiters leaked");
    }
}

impl Drop for EngineHarness {
    fn drop(&mut self) {
        self.engine.shutdown_all(true);
        if self.wake_registered
            && let Some(fd) = self.cmd_rx.read_fd()
        {
            self.engine.reactor.del_read(fd);
            self.wake_registered = false;
        }
        self.cmd_rx.close_read_fd();
        self.cmd_sender.close_write_fd();
    }
}

fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key)? {
        Reply::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
    match field(reply, key)? {
        Reply::Int(n) => Some(*n),
        _ => None,
    }
}

struct RecordingSignal {
    events_lock: Arc<(Mutex<EventQueue>, Condvar)>,
    calls: Mutex<Vec<(SubscriptionLease, WakeReason, bool)>>,
}

impl RecordingSignal {
    fn new(events_lock: Arc<(Mutex<EventQueue>, Condvar)>) -> Self {
        Self {
            events_lock,
            calls: Mutex::new(Vec::new()),
        }
    }

    fn take(&self) -> Vec<(SubscriptionLease, WakeReason, bool)> {
        let mut guard = self
            .calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }
}

impl WakeSignal for RecordingSignal {
    fn wake(&self, lease: SubscriptionLease, reason: WakeReason) {
        // Prove the EventQueue mutex is NOT held while WakeBatch::flush runs.
        let lock_was_free = self.events_lock.0.try_lock().is_ok();
        let mut guard = self
            .calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push((lease, reason, lock_was_free));
    }
}

#[test]
fn ready_at_registration_oneshot_and_persistent() {
    let mut h = EngineHarness::new();
    h.spawn(
        "prebuffered",
        &["/bin/sh", "-c", "printf 'already-here'; exit 0"],
        4096,
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    while h.lock_events().is_empty() && Instant::now() < deadline {
        h.poll_once(Some(25));
    }
    assert!(!h.lock_events().is_empty());

    let ws = WaitSet::new();
    let (k1, n1) = ws.register_with_notifier(SourceId(1)).unwrap();
    let status_one = h.subscribe(SubscriptionMode::OneShot, WakeTarget::WaitSet(n1));
    assert_eq!(status_one, RegisterStatus::Ready(None));
    assert_eq!(h.readiness_stats().active, 0);
    assert_eq!(h.readiness_stats().armed, 0);

    let (k2, n2) = ws.register_with_notifier(SourceId(2)).unwrap();
    let RegisterStatus::Ready(Some(lease)) =
        h.subscribe(SubscriptionMode::Persistent, WakeTarget::WaitSet(n2))
    else {
        panic!("expected Ready(Some(lease)) for persistent subscription");
    };
    assert_eq!(h.readiness_stats().active, 1);
    assert_eq!(h.readiness_stats().armed, 0);

    // Re-arming before draining still observes readiness and stays disarmed.
    assert_eq!(h.rearm(lease), RearmStatus::Ready);

    // Wait for exit if only stdout arrived so far, then drain everything.
    let mut saw_exit = false;
    while !saw_exit && Instant::now() < deadline {
        for ev in h.drain_events() {
            if field_str(&ev, "stream") == Some("exit") {
                saw_exit = true;
            }
        }
        if !saw_exit {
            h.poll_once(Some(25));
        }
    }
    assert!(saw_exit);

    // Drained empty -> re-arm succeeds.
    assert_eq!(h.rearm(lease), RearmStatus::Armed);
    assert_eq!(h.readiness_stats().armed, 1);
    assert!(h.cancel(lease));
    assert!(!h.cancel(lease));
    assert!(ws.cancel(k1));
    assert!(ws.cancel(k2));

    assert_eq!(h.ack("prebuffered"), Ok(0));
    h.assert_clean_engine();
    assert_eq!(ws.stats().active, 0);
    assert_eq!(ws.stats().ready, 0);
}

#[test]
fn cancel_waiter_while_child_continues_no_late_wake_or_leak() {
    let mut h = EngineHarness::new();
    h.spawn(
        "keep-running",
        &[
            "/bin/sh",
            "-c",
            "IFS= read -r line; printf '%s\\n' \"$line\"; exit 0",
        ],
        4096,
    );

    let cancelled_ws = WaitSet::new();
    let (cancelled_key, cancelled_notif) =
        cancelled_ws.register_with_notifier(SourceId(10)).unwrap();
    let RegisterStatus::Armed(cancelled_lease) = h.subscribe(
        SubscriptionMode::OneShot,
        WakeTarget::WaitSet(cancelled_notif),
    ) else {
        panic!("expected Armed for cancelled waiter");
    };

    let active_ws = WaitSet::new();
    let (active_key, active_notif) = active_ws.register_with_notifier(POOL_SOURCE).unwrap();
    let RegisterStatus::Armed(active_lease) = h.subscribe(
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(active_notif),
    ) else {
        panic!("expected Armed for active waiter");
    };

    assert_eq!(h.readiness_stats().active, 2);
    assert_eq!(h.readiness_stats().armed, 2);

    // Cancel first waiter while the child is still blocked on stdin.
    assert!(h.cancel(cancelled_lease));
    assert!(cancelled_ws.cancel(cancelled_key));
    assert_eq!(h.readiness_stats().active, 1);
    assert_eq!(h.readiness_stats().armed, 1);

    // Release the barrier child; it must complete normally and wake only active_ws.
    h.release_barrier("keep-running", "continue\n");
    let mut out = Vec::new();
    let mut saw_exit = false;
    let mut ready = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !saw_exit && Instant::now() < deadline {
        h.poll_once(Some(25));
        if active_ws.try_drain(16, &mut ready) > 0 {
            ready.clear();
            for ev in h.drain_events() {
                match field_str(&ev, "stream") {
                    Some("stdout") => {
                        if let Some(Reply::Bytes(b)) = field(&ev, "data") {
                            out.extend_from_slice(b);
                        }
                    }
                    Some("exit") => {
                        assert_eq!(field_i64(&ev, "exit_code"), Some(0));
                        saw_exit = true;
                    }
                    _ => {}
                }
            }
            if !saw_exit {
                let mut rearm = h.rearm(active_lease);
                while rearm == RearmStatus::Ready {
                    for ev in h.drain_events() {
                        match field_str(&ev, "stream") {
                            Some("stdout") => {
                                if let Some(Reply::Bytes(b)) = field(&ev, "data") {
                                    out.extend_from_slice(b);
                                }
                            }
                            Some("exit") => {
                                assert_eq!(field_i64(&ev, "exit_code"), Some(0));
                                saw_exit = true;
                            }
                            _ => {}
                        }
                    }
                    rearm = h.rearm(active_lease);
                }
            }
        }
    }

    assert!(saw_exit);
    assert_eq!(out, b"continue\n");

    let mut cancelled_ready = Vec::new();
    assert_eq!(
        cancelled_ws.wait_timeout(Duration::from_millis(20), 4, &mut cancelled_ready),
        WaitStatus::TimedOut
    );
    assert!(cancelled_ready.is_empty());
    assert_eq!(cancelled_ws.stats().active, 0);
    assert_eq!(cancelled_ws.stats().ready, 0);
    assert_eq!(cancelled_ws.waiter_count(), 0);

    assert!(h.cancel(active_lease));
    assert!(active_ws.cancel(active_key));
    assert_eq!(active_ws.stats().active, 0);
    assert_eq!(active_ws.waiter_count(), 0);
    assert_eq!(h.ack("keep-running"), Ok(0));
    h.assert_clean_engine();
}

#[test]
fn two_streams_and_terminal_exit_preserve_order() {
    let mut h = EngineHarness::new();
    let ws = WaitSet::new();
    let (key, notif) = ws.register_with_notifier(POOL_SOURCE).unwrap();
    let RegisterStatus::Armed(lease) =
        h.subscribe(SubscriptionMode::Persistent, WakeTarget::WaitSet(notif))
    else {
        panic!("expected Armed");
    };

    h.spawn(
        "dual",
        &[
            "/bin/sh",
            "-c",
            "printf 'out-1\\n'; printf 'err-1\\n' >&2; exit 7",
        ],
        4096,
    );

    let mut all = Vec::new();
    let mut ready = Vec::new();
    let mut saw_exit = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !saw_exit && Instant::now() < deadline {
        h.poll_once(Some(25));
        if ws.try_drain(8, &mut ready) > 0 {
            ready.clear();
            loop {
                for ev in h.drain_events() {
                    if field_str(&ev, "stream") == Some("exit") {
                        saw_exit = true;
                    }
                    all.push(ev);
                }
                if saw_exit || h.rearm(lease) != RearmStatus::Ready {
                    break;
                }
            }
        }
    }

    assert!(saw_exit);
    let exit_idx = all
        .iter()
        .position(|ev| field_str(ev, "stream") == Some("exit"))
        .unwrap();
    assert_eq!(exit_idx, all.len() - 1, "exit must be the terminal event");

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut prev_seq = 0i64;
    for ev in &all {
        let seq = field_i64(ev, "seq").unwrap();
        assert!(seq > prev_seq, "sequence must strictly increase");
        prev_seq = seq;
        match field_str(ev, "stream") {
            Some("stdout") => {
                if let Some(Reply::Bytes(b)) = field(ev, "data") {
                    stdout.extend_from_slice(b);
                }
            }
            Some("stderr") => {
                if let Some(Reply::Bytes(b)) = field(ev, "data") {
                    stderr.extend_from_slice(b);
                }
            }
            Some("exit") => {
                assert_eq!(field_i64(ev, "exit_code"), Some(7));
                assert_eq!(field_i64(ev, "signal"), Some(0));
            }
            other => panic!("unexpected stream: {other:?}"),
        }
    }
    assert_eq!(stdout, b"out-1\n");
    assert_eq!(stderr, b"err-1\n");

    assert!(h.cancel(lease));
    assert!(ws.cancel(key));
    assert_eq!(h.ack("dual"), Ok(7));
    h.assert_clean_engine();
}

#[test]
fn overflow_lag_reporting_and_bounded_replay_preserved() {
    let mut h = EngineHarness::new();
    let ring_limit = 4096usize;
    h.spawn(
        "overflow",
        &["/bin/sh", "-c", "IFS= read -r line; printf 'done'; exit 0"],
        ring_limit,
    );
    let slot = *h.engine.id_to_slot.get("overflow").unwrap();

    let sig = Arc::new(RecordingSignal::new(Arc::clone(&h.events)));
    let RegisterStatus::Armed(lease) = h.subscribe(
        SubscriptionMode::Persistent,
        WakeTarget::Signal(Arc::clone(&sig) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected Armed");
    };

    // Flood past EVENT_QUEUE_HIGH_WATER (1 MiB) while the waiter stays disarmed.
    let chunk = vec![b'x'; 256 * 1024];
    for _ in 0..8 {
        h.engine.emit_stream_chunk(slot, "stdout", chunk.clone());
    }

    // Persistent subscription fires exactly once and reports lock freedom.
    let wakes = sig.take();
    assert_eq!(wakes.len(), 1);
    assert_eq!(wakes[0], (lease, WakeReason::Ready, true));

    // Bounded replay ring retained at most ring_limit bytes (single last chunk kept when > limit).
    let proc = h.engine.procs.get(&slot).unwrap();
    assert_eq!(proc.ring.len(), 1);
    assert!(proc.dropped_bytes > 0);
    assert!(proc.lagged_chunks > 0);
    assert!(proc.lagged_bytes > 0);
    let expected_lag_chunks = proc.lagged_chunks;
    let expected_lag_bytes = proc.lagged_bytes;

    // Drain the full queue and re-arm so the exit path wakes with lagged + exit.
    let drained_before_exit = h.drain_events();
    assert!(!drained_before_exit.is_empty());
    assert_eq!(h.rearm(lease), RearmStatus::Armed);

    // Release barrier so child exits; lagged event must arrive strictly before exit.
    h.release_barrier("overflow", "go\n");
    let mut all = Vec::new();
    let mut saw_exit = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !saw_exit && Instant::now() < deadline {
        h.poll_once(Some(25));
        for ev in h.drain_events() {
            if field_str(&ev, "stream") == Some("exit") {
                saw_exit = true;
            }
            all.push(ev);
        }
    }
    assert!(saw_exit);

    let lag_idx = all
        .iter()
        .position(|ev| field_str(ev, "stream") == Some("lagged"))
        .unwrap();
    let exit_idx = all
        .iter()
        .position(|ev| field_str(ev, "stream") == Some("exit"))
        .unwrap();
    assert!(lag_idx < exit_idx, "lagged must precede exit");
    assert_eq!(
        field_i64(&all[lag_idx], "dropped_chunks"),
        Some(i64::try_from(expected_lag_chunks).unwrap())
    );
    assert_eq!(
        field_i64(&all[lag_idx], "dropped_bytes"),
        Some(i64::try_from(expected_lag_bytes).unwrap())
    );
    assert_eq!(field_i64(&all[exit_idx], "exit_code"), Some(0));

    // Only one wake needed for the combined lagged + exit batch.
    let exit_wakes = sig.take();
    assert_eq!(exit_wakes.len(), 1);
    assert_eq!(exit_wakes[0], (lease, WakeReason::Ready, true));

    assert!(h.cancel(lease));
    assert_eq!(h.ack("overflow"), Ok(0));
    h.assert_clean_engine();
}

#[test]
fn shutdown_wakes_wait_sets_and_rotates_epoch_cleanly() {
    let mut h = EngineHarness::new();
    h.spawn(
        "victim",
        &["/bin/sh", "-c", "IFS= read -r line; exit 0"],
        4096,
    );
    let victim_pid = h.engine.procs.values().next().map(|p| p.pid).unwrap();

    let ws = WaitSet::new();
    let (ws_key, ws_notif) = ws.register_with_notifier(POOL_SOURCE).unwrap();
    let RegisterStatus::Armed(ws_lease) =
        h.subscribe(SubscriptionMode::OneShot, WakeTarget::WaitSet(ws_notif))
    else {
        panic!("expected Armed for WaitSet subscriber");
    };

    let sig_armed = Arc::new(RecordingSignal::new(Arc::clone(&h.events)));
    let RegisterStatus::Armed(sig_lease_armed) = h.subscribe(
        SubscriptionMode::Persistent,
        WakeTarget::Signal(Arc::clone(&sig_armed) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected Armed for persistent signal");
    };

    // Seed one event to create a disarmed persistent subscriber as well.
    h.lock_events().push(Reply::Unit, 16);
    let sig_disarmed = Arc::new(RecordingSignal::new(Arc::clone(&h.events)));
    let RegisterStatus::Ready(Some(sig_lease_disarmed)) = h.subscribe(
        SubscriptionMode::Persistent,
        WakeTarget::Signal(Arc::clone(&sig_disarmed) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected Ready(Some(lease)) for disarmed persistent signal");
    };

    assert_eq!(h.readiness_stats().active, 3);
    assert_eq!(h.readiness_stats().armed, 2);

    h.engine.shutdown_all(true);

    // WaitSet received wake from shutdown.
    let mut ready = Vec::new();
    assert_eq!(
        ws.try_drain(4, &mut ready),
        1,
        "shutdown must wake WaitSet subscriber"
    );
    assert_eq!(ready[0].source, POOL_SOURCE);

    // Both armed and disarmed persistent signals received WakeReason::Closed outside the lock.
    assert_eq!(
        sig_armed.take(),
        vec![(sig_lease_armed, WakeReason::Closed, true)]
    );
    assert_eq!(
        sig_disarmed.take(),
        vec![(sig_lease_disarmed, WakeReason::Closed, true)]
    );

    // Old leases are rejected in the rotated epoch.
    assert!(!h.cancel(ws_lease));
    assert_eq!(h.rearm(sig_lease_armed), RearmStatus::Rejected);
    assert_eq!(h.rearm(sig_lease_disarmed), RearmStatus::Rejected);
    assert!(!h.cancel(sig_lease_armed));

    // New subscriptions after shutdown work in the fresh epoch.
    let (_k2, n2) = ws.register_with_notifier(SourceId(99)).unwrap();
    let RegisterStatus::Armed(new_lease) =
        h.subscribe(SubscriptionMode::OneShot, WakeTarget::WaitSet(n2))
    else {
        panic!("expected Armed in new epoch");
    };
    assert!(h.cancel(new_lease));
    assert!(ws.cancel(ws_key));
    assert_eq!(
        serve(
            "faber:process/pid_alive",
            &[Arg::Int(i64::from(victim_pid))]
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(false)
    );
    h.assert_clean_engine();
}

#[test]
fn public_api_stdin_barrier_ack_and_reuse_no_leaks() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::process_pool::reset_pool();

    let ws = WaitSet::new();
    let (key, notif) = ws.register_with_notifier(POOL_SOURCE).unwrap();
    let RegisterStatus::Armed(lease) =
        process::subscribe_pool_readiness(SubscriptionMode::Persistent, WakeTarget::WaitSet(notif))
            .unwrap()
    else {
        panic!("expected Armed from subscribe_pool_readiness");
    };

    let mut spawned_pids = Vec::new();
    for round in 0..2 {
        let token = format!("round-{round}\n");
        let spawned = serve(
            "faber:process/pool_spawn",
            &[
                Arg::Str("reuse-id".into()),
                Arg::Str(format!("spec-{round}")),
                Arg::Strs(vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "IFS= read -r line; printf '%s\\n' \"$line\"; exit 0".into(),
                ]),
            ],
        )
        .unwrap()
        .unwrap();
        spawned_pids.push(field_i64(&spawned, "pid").unwrap());

        serve(
            "faber:process/pool_send",
            &[Arg::Str("reuse-id".into()), Arg::Str(token.clone())],
        )
        .unwrap()
        .unwrap();
        serve("faber:process/pool_eof", &[Arg::Str("reuse-id".into())])
            .unwrap()
            .unwrap();

        let mut ready: Vec<ReadyEvent> = Vec::new();
        let mut out = Vec::new();
        let mut saw_exit = false;
        let deadline = Instant::now() + Duration::from_secs(10);
        while !saw_exit && Instant::now() < deadline {
            let status = ws.wait_timeout(Duration::from_millis(200), 8, &mut ready);
            if status == WaitStatus::Ready(1) {
                ready.clear();
                loop {
                    let Reply::List(batch) = serve(
                        "faber:process/pool_next_events",
                        &[Arg::Int(0), Arg::Int(64)],
                    )
                    .unwrap()
                    .unwrap() else {
                        panic!("expected Reply::List");
                    };
                    for ev in batch {
                        match field_str(&ev, "stream") {
                            Some("stdout") => {
                                if let Some(Reply::Bytes(b)) = field(&ev, "data") {
                                    out.extend_from_slice(b);
                                }
                            }
                            Some("exit") => {
                                assert_eq!(field_i64(&ev, "exit_code"), Some(0));
                                saw_exit = true;
                            }
                            _ => {}
                        }
                    }
                    if process::rearm_pool_readiness(lease).unwrap() != RearmStatus::Ready {
                        break;
                    }
                }
            }
        }
        assert!(saw_exit, "round {round} timed out waiting for exit");
        assert_eq!(out, token.as_bytes());

        let acked = serve("faber:process/pool_ack", &[Arg::Str("reuse-id".into())])
            .unwrap()
            .unwrap();
        assert_eq!(acked, Reply::Int(0));
    }

    assert!(process::cancel_pool_readiness(lease).unwrap());
    assert!(!process::cancel_pool_readiness(lease).unwrap());
    assert!(ws.cancel(key));

    let Reply::List(remaining) = serve("faber:process/pool_list", &[]).unwrap().unwrap() else {
        panic!("expected list");
    };
    assert!(remaining.is_empty());
    for pid in spawned_pids {
        assert_eq!(
            serve("faber:process/pid_alive", &[Arg::Int(pid)])
                .unwrap()
                .unwrap(),
            Reply::Bool(false)
        );
    }

    let stats = crate::process_pool::readiness_stats().unwrap();
    assert_eq!(stats.active, 0);
    assert_eq!(stats.armed, 0);
    assert_eq!(ws.stats().active, 0);
    assert_eq!(ws.stats().ready, 0);
    assert_eq!(ws.waiter_count(), 0);
}

#[test]
fn real_stdin_barrier_fanout_zero_waiter_or_child_leak() {
    const COUNT: usize = 8;
    let mut h = EngineHarness::new();
    let ws = WaitSet::new();
    let (key, notif) = ws.register_with_notifier(POOL_SOURCE).unwrap();
    let RegisterStatus::Armed(lease) =
        h.subscribe(SubscriptionMode::Persistent, WakeTarget::WaitSet(notif))
    else {
        panic!("expected Armed");
    };

    let cancelled_ws = WaitSet::new();
    let (ckey, cnotif) = cancelled_ws.register_with_notifier(SourceId(2)).unwrap();
    let RegisterStatus::Armed(clease) =
        h.subscribe(SubscriptionMode::OneShot, WakeTarget::WaitSet(cnotif))
    else {
        panic!("expected Armed");
    };

    let mut pids = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        let id = format!("fan-{i}");
        let spawned = h.spawn(
            &id,
            &[
                "/bin/sh",
                "-c",
                "IFS= read -r line; printf '%s\\n' \"$line\"; exit 0",
            ],
            4096,
        );
        pids.push(field_i64(&spawned, "pid").unwrap());
    }

    // Cancel extra waiter mid-flight while all barrier children remain blocked on stdin.
    assert!(h.cancel(clease));
    assert!(cancelled_ws.cancel(ckey));

    // Release barriers in reverse order.
    for i in (0..COUNT).rev() {
        h.release_barrier(&format!("fan-{i}"), &format!("tok-{i}\n"));
    }

    let mut stdout_by_id: HashMap<String, Vec<u8>> = HashMap::new();
    let mut exits = 0usize;
    let mut ready = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while exits < COUNT && Instant::now() < deadline {
        h.poll_once(Some(25));
        if ws.try_drain(8, &mut ready) > 0 {
            ready.clear();
            loop {
                for ev in h.drain_events() {
                    let id = field_str(&ev, "id").unwrap().to_owned();
                    match field_str(&ev, "stream") {
                        Some("stdout") => {
                            if let Some(Reply::Bytes(b)) = field(&ev, "data") {
                                stdout_by_id.entry(id).or_default().extend_from_slice(b);
                            }
                        }
                        Some("exit") => {
                            assert_eq!(field_i64(&ev, "exit_code"), Some(0));
                            exits += 1;
                        }
                        _ => {}
                    }
                }
                if exits >= COUNT || h.rearm(lease) != RearmStatus::Ready {
                    break;
                }
            }
        }
    }

    assert_eq!(exits, COUNT);
    for i in 0..COUNT {
        let id = format!("fan-{i}");
        assert_eq!(
            stdout_by_id.get(&id).map(Vec::as_slice),
            Some(format!("tok-{i}\n").as_bytes())
        );
        assert_eq!(h.ack(&id), Ok(0));
    }
    for pid in pids {
        assert_eq!(
            serve("faber:process/pid_alive", &[Arg::Int(pid)])
                .unwrap()
                .unwrap(),
            Reply::Bool(false)
        );
    }

    assert!(h.cancel(lease));
    assert!(ws.cancel(key));
    assert_eq!(ws.stats().active, 0);
    assert_eq!(ws.stats().ready, 0);
    assert_eq!(ws.waiter_count(), 0);
    assert_eq!(cancelled_ws.stats().active, 0);
    assert_eq!(cancelled_ws.waiter_count(), 0);
    h.assert_clean_engine();
}
