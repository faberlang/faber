use super::*;
use crate::reactor_wake::{CommandSender, SendStatus, WakeWrite, wake_channel};
use std::process::Stdio;
use std::sync::{Arc, Condvar, Mutex};

struct TestEngine {
    engine: PoolEngine,
    cmd_sender: CommandSender<PoolCmd>,
    cmd_rx: CommandReceiver<PoolCmd>,
    wake_registered: bool,
    events: Arc<(Mutex<EventQueue>, Condvar)>,
}

impl TestEngine {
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

    fn drain_events(&self) -> Vec<Reply> {
        let (lock, _) = &*self.events;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.pop_batch(1024)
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

    fn spawn(&mut self, id: &str, argv: &[&str], timeout_ms: i64, tombstone_ms: u64) -> Reply {
        self.engine
            .spawn_proc(SpawnSpec {
                id: id.to_owned(),
                spec_hash: "test".to_owned(),
                argv: argv.iter().map(|s| (*s).to_owned()).collect(),
                cwd: None,
                env: Vec::new(),
                timeout_ms,
                ring_bytes: 16 * 1024,
                tombstone_ms,
                log_path: None,
                replace_exited: true,
            })
            .unwrap()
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

    fn insert_synthetic_proc(&mut self, id: &str, state: ProcState) -> (u64, ProcTimerKey) {
        let slot = self.engine.alloc_slot();
        let generation = self.engine.alloc_generation();
        let proc = ManagedProc {
            id: id.to_owned(),
            spec_hash: "synthetic".to_owned(),
            generation,
            pid: 0,
            pgid: 0,
            stdin: None,
            stdin_queue: VecDeque::new(),
            stdin_eof: false,
            stdin_write_armed: false,
            stdout: None,
            stderr: None,
            state,
            was_cancelled: false,
            reap_retry_armed: false,
            reap_retry_attempts: 0,
            tombstone_ms: 300_000,
            started_ms: 0,
            seq_lo: 0,
            seq_hi: 0,
            ring: VecDeque::new(),
            ring_bytes: 0,
            ring_limit: 1024,
            dropped_bytes: 0,
            stderr_tail: VecDeque::new(),
            log_file: None,
            lagged_bytes: 0,
            lagged_chunks: 0,
        };
        let key = proc.timer_key(slot);
        self.engine.id_to_slot.insert(id.to_owned(), slot);
        self.engine.procs.insert(slot, proc);
        (slot, key)
    }

    fn wait_for_exits(&mut self, expected: usize, max_wait: Duration) -> Vec<Reply> {
        let mut all = Vec::new();
        let mut exits = 0usize;
        let deadline = Instant::now() + max_wait;
        while exits < expected && Instant::now() < deadline {
            self.engine.process_timers(Instant::now());
            let rem = deadline.saturating_duration_since(Instant::now());
            let wait_ms = self
                .engine
                .next_wait_timeout_ms(Instant::now())
                .map_or(duration_to_wait_ms(rem).min(25), |ms| {
                    ms.min(duration_to_wait_ms(rem)).min(25)
                });
            self.poll_once(Some(wait_ms));
            for ev in self.drain_events() {
                if field_str(&ev, "stream") == Some("exit") {
                    exits += 1;
                }
                all.push(ev);
            }
        }
        assert_eq!(exits, expected, "timed out waiting for {expected} exits");
        all
    }
}

impl Drop for TestEngine {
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

#[test]
fn deadline_visits_scale_with_expiries_not_inactive_population() {
    let mut t = TestEngine::new();
    let base = Instant::now();
    assert_eq!(t.engine.next_wait_timeout_ms(base), None);

    // 1,999 inactive far-future tombstones + 1,000 inactive far-future running timeouts.
    let far = base + Duration::from_secs(3600);
    for i in 0..1_999usize {
        let (_, key) = t.insert_synthetic_proc(
            &format!("tomb-{i}"),
            ProcState::Exited {
                exit_code: 0,
                signal: 0,
                exited_ms: 0,
            },
        );
        t.engine
            .deadlines
            .schedule(key, ProcTimerKind::Tombstone, far);
    }
    for i in 0..1_000usize {
        let (_, key) = t.insert_synthetic_proc(&format!("run-{i}"), ProcState::Running);
        t.engine
            .deadlines
            .schedule(key, ProcTimerKind::Timeout, far);
    }

    // One soon-to-expire tombstone.
    let (exp_slot, exp_key) = t.insert_synthetic_proc(
        "expiring",
        ProcState::Exited {
            exit_code: 7,
            signal: 0,
            exited_ms: 0,
        },
    );
    let soon = base + Duration::from_millis(10);
    t.engine
        .deadlines
        .schedule(exp_key, ProcTimerKind::Tombstone, soon);

    assert_eq!(t.engine.procs.len(), 3_000);
    assert_eq!(t.engine.deadlines.len(), 3_000);
    assert_eq!(t.engine.next_wait_timeout_ms(base), Some(10));

    // Before the single deadline: zero entries visited.
    let before = t.engine.process_timers(base + Duration::from_millis(9));
    assert_eq!(before, 0);
    assert_eq!(t.engine.timer_metrics.deadline_visits, 0);
    assert!(t.engine.procs.contains_key(&exp_slot));

    // At the single deadline: exactly 1 entry visited, only `expiring` removed.
    let at_dl = t.engine.process_timers(soon);
    assert_eq!(at_dl, 1);
    assert_eq!(t.engine.timer_metrics.deadline_visits, 1);
    assert_eq!(t.engine.timer_metrics.tombstone_fires, 1);
    assert!(!t.engine.procs.contains_key(&exp_slot));
    assert!(!t.engine.id_to_slot.contains_key("expiring"));
    assert_eq!(t.engine.procs.len(), 2_999);
    assert_eq!(t.engine.deadlines.len(), 2_999);
    assert_eq!(t.engine.next_wait_timeout_ms(soon), Some(3_599_990));

    println!(
        "process_pool_deadline_visits: inactive=2999 expired=1 before_visits={before} \
         at_deadline_visits={at_dl} total_visits={} remaining_procs={} heap_len={}",
        t.engine.timer_metrics.deadline_visits,
        t.engine.procs.len(),
        t.engine.deadlines.heap_len()
    );
}

#[test]
fn child_exiting_at_deadline_and_unrelated_isolation() {
    let mut t = TestEngine::new();

    // Unrelated OS child spawned outside the pool must never be reaped.
    let mut unrelated = std::process::Command::new("/bin/sh")
        .args(["-c", "sleep 0.2; exit 3"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    // Long-lived sibling inside the pool must stay untouched.
    t.spawn("sibling", &["/bin/cat"], 60_000, 300_000);
    let sibling_slot = *t.engine.id_to_slot.get("sibling").unwrap();

    // Spawn a child that exits cleanly with code 9; simulate its Timeout firing
    // right as it exits before EVFILT_PROC has been drained.
    t.spawn(
        "at-deadline",
        &["/bin/sh", "-c", "printf ok; exit 9"],
        5_000,
        300_000,
    );
    let slot = *t.engine.id_to_slot.get("at-deadline").unwrap();
    let key = t.engine.procs.get(&slot).unwrap().timer_key(slot);
    let now = Instant::now();
    // Wait until child has actually exited without draining reactor events.
    let spin_deadline = now + Duration::from_secs(2);
    loop {
        if Instant::now() >= spin_deadline {
            panic!("child did not exit in time");
        }
        let pid = t.engine.procs.get(&slot).unwrap().pid;
        // Poll briefly for zombie state before testing stale timeout delivery.
        let mut status: libc::c_int = 0;
        let rc = unsafe { libc::waitpid(pid, &raw mut status, libc::WNOHANG) };
        if rc == pid {
            // Re-verify stale timeout path on already-exited child directly below.
            let exit_code = if libc::WIFEXITED(status) {
                i64::from(libc::WEXITSTATUS(status))
            } else {
                -1
            };
            assert_eq!(exit_code, 9);
            t.engine.reactor.del_proc_exit(pid);
            t.engine.finish_reaped_slot(slot, exit_code, 0, now);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    // Re-inject a timeout right at the deadline; it must be ignored.
    t.engine
        .deadlines
        .schedule(key, ProcTimerKind::Timeout, now);
    t.engine.process_timers(now);

    let events = t.drain_events();
    let exit_ev = events
        .iter()
        .find(|ev| {
            field_str(ev, "id") == Some("at-deadline") && field_str(ev, "stream") == Some("exit")
        })
        .unwrap();
    assert_eq!(field_i64(exit_ev, "exit_code"), Some(9));
    assert_eq!(field_i64(exit_ev, "signal"), Some(0));
    assert_eq!(t.engine.timer_metrics.timeout_fires, 0);
    assert!(t.engine.timer_metrics.stale_ignored >= 1);

    // Also test a live child whose Timeout fires immediately after it becomes a zombie
    // (before reactor poll).
    t.spawn("race-exit", &["/bin/sh", "-c", "exit 11"], 60_000, 300_000);
    let race_slot = *t.engine.id_to_slot.get("race-exit").unwrap();
    let race_key = t.engine.procs.get(&race_slot).unwrap().timer_key(race_slot);
    std::thread::sleep(Duration::from_millis(50));
    // Fire Timeout directly while still ProcState::Running in pool table.
    let fire_at = Instant::now();
    t.engine
        .deadlines
        .schedule(race_key, ProcTimerKind::Timeout, fire_at);
    t.engine.process_timers(fire_at);
    assert!(t.engine.procs.get(&race_slot).unwrap().is_exited());
    assert!(!t.engine.procs.get(&race_slot).unwrap().was_cancelled);
    let race_events = t.drain_events();
    let race_exit = race_events
        .iter()
        .find(|ev| {
            field_str(ev, "id") == Some("race-exit") && field_str(ev, "stream") == Some("exit")
        })
        .unwrap();
    assert_eq!(field_i64(race_exit, "exit_code"), Some(11));
    assert_eq!(field_i64(race_exit, "signal"), Some(0));

    // Trigger unrelated SIGCHLD reaping check; sibling and unrelated child survive.
    t.engine.reap_pending(Instant::now());
    assert!(matches!(
        t.engine.procs.get(&sibling_slot).unwrap().state,
        ProcState::Running
    ));
    let unrelated_status = unrelated.wait().unwrap();
    assert_eq!(unrelated_status.code(), Some(3));

    assert_eq!(t.ack("at-deadline"), Ok(9));
    assert_eq!(t.ack("race-exit"), Ok(11));
    assert!(matches!(
        t.engine.procs.get(&sibling_slot).unwrap().state,
        ProcState::Running
    ));
}

#[test]
fn replacement_id_and_stale_escalation_are_rejected() {
    let mut t = TestEngine::new();

    // First occupant exits cleanly and stays as an unacked tombstone.
    t.spawn("worker", &["/bin/sh", "-c", "exit 5"], 60_000, 300_000);
    let old_slot = *t.engine.id_to_slot.get("worker").unwrap();
    let old_key = t.engine.procs.get(&old_slot).unwrap().timer_key(old_slot);
    t.wait_for_exits(1, Duration::from_secs(5));
    assert!(t.engine.procs.get(&old_slot).unwrap().is_exited());

    // Replace exited ID with a new long-lived TERM-ignoring process so we can verify
    // grace extension and immediate SIGKILL escalation.
    t.spawn(
        "worker",
        &["/bin/sh", "-c", "trap '' TERM; printf R; sleep 60"],
        60_000,
        300_000,
    );
    let new_slot = *t.engine.id_to_slot.get("worker").unwrap();
    let new_key = t.engine.procs.get(&new_slot).unwrap().timer_key(new_slot);
    assert_ne!(old_slot, new_slot);
    assert_ne!(old_key.generation, new_key.generation);
    assert!(!t.engine.procs.contains_key(&old_slot));

    // Wait for readiness byte so the TERM trap is installed before cancelling.
    let ready_deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_ready = false;
    while !saw_ready && Instant::now() < ready_deadline {
        t.poll_once(Some(25));
        for ev in t.drain_events() {
            if field_str(&ev, "id") == Some("worker") && field_str(&ev, "stream") == Some("stdout")
            {
                saw_ready = true;
            }
        }
    }
    assert!(saw_ready, "replacement worker never signalled readiness");

    // Inject stale timers: old slot/gen, new slot with old gen, and premature escalation.
    let now = Instant::now();
    t.engine
        .deadlines
        .schedule(old_key, ProcTimerKind::Escalation, now);
    t.engine
        .deadlines
        .schedule(old_key, ProcTimerKind::Tombstone, now);
    t.engine.deadlines.schedule(
        ProcTimerKey {
            slot: new_slot,
            generation: old_key.generation,
        },
        ProcTimerKind::Escalation,
        now,
    );
    t.engine
        .deadlines
        .schedule(new_key, ProcTimerKind::Escalation, now);
    t.engine
        .deadlines
        .schedule(new_key, ProcTimerKind::Tombstone, now);

    t.engine.process_timers(now);
    assert_eq!(t.engine.timer_metrics.escalation_fires, 0);
    assert_eq!(t.engine.timer_metrics.tombstone_fires, 0);
    assert_eq!(t.engine.timer_metrics.stale_ignored, 5);
    assert!(matches!(
        t.engine.procs.get(&new_slot).unwrap().state,
        ProcState::Running
    ));

    // Begin cancel with 50ms grace, then extend to 5,000ms; old 50ms escalation must not fire.
    let cancel_t0 = Instant::now();
    t.engine.begin_cancel(new_slot, 50, cancel_t0).unwrap();
    t.engine.begin_cancel(new_slot, 5_000, cancel_t0).unwrap();
    t.engine
        .process_timers(cancel_t0 + Duration::from_millis(100));
    assert_eq!(t.engine.timer_metrics.escalation_fires, 0);
    assert!(matches!(
        t.engine.procs.get(&new_slot).unwrap().state,
        ProcState::Cancelling { kill_at: Some(_) }
    ));

    // Escalate immediately with grace_ms = 0; pending Escalation timer must be cancelled.
    t.engine.begin_cancel(new_slot, 0, cancel_t0).unwrap();
    assert!(
        !t.engine
            .deadlines
            .cancel(new_key, ProcTimerKind::Escalation)
    );
    assert!(matches!(
        t.engine.procs.get(&new_slot).unwrap().state,
        ProcState::Cancelling { kill_at: None }
    ));

    let events = t.wait_for_exits(1, Duration::from_secs(5));
    let exit_ev = events
        .iter()
        .find(|ev| field_str(ev, "stream") == Some("exit"))
        .unwrap();
    assert_eq!(field_i64(exit_ev, "signal"), Some(i64::from(libc::SIGKILL)));

    assert_eq!(t.ack("worker"), Ok(-1));
    assert!(t.engine.procs.is_empty());
    assert!(t.engine.deadlines.is_empty());
    assert_eq!(t.engine.deadlines.heap_len(), 0);
}

#[test]
fn inherited_pipes_do_not_block_exit_and_shutdown_clears_state() {
    let mut t = TestEngine::new();

    // Parent prints stdout/stderr and exits while a grandchild keeps both pipes open.
    t.spawn(
        "inherit-exit",
        &[
            "/bin/sh",
            "-c",
            "(sleep 30) & printf 'gc=%s\\n' \"$!\"; printf 'err\\n' >&2; exit 0",
        ],
        60_000,
        300_000,
    );

    let events = t.wait_for_exits(1, Duration::from_secs(5));
    let mut out = Vec::new();
    let mut err = Vec::new();
    for ev in &events {
        match field_str(ev, "stream") {
            Some("stdout") => {
                if let Some(Reply::Bytes(b)) = field(ev, "data") {
                    out.extend_from_slice(b);
                }
            }
            Some("stderr") => {
                if let Some(Reply::Bytes(b)) = field(ev, "data") {
                    err.extend_from_slice(b);
                }
            }
            _ => {}
        }
    }
    let out_str = String::from_utf8_lossy(&out);
    assert!(out_str.starts_with("gc="), "unexpected stdout: {out_str:?}");
    assert_eq!(err, b"err\n");

    let slot = *t.engine.id_to_slot.get("inherit-exit").unwrap();
    let proc = t.engine.procs.get(&slot).unwrap();
    assert!(proc.stdout.is_none());
    assert!(proc.stderr.is_none());
    assert!(proc.stdin.is_none());
    assert_eq!(t.ack("inherit-exit"), Ok(0));

    // Clean up the orphaned grandchild spawned by the shell test fixture.
    if let Some(gc_pid) = out_str
        .trim()
        .strip_prefix("gc=")
        .and_then(|s| s.parse::<i32>().ok())
        && gc_pid > 0
    {
        unsafe {
            libc::kill(gc_pid, libc::SIGKILL);
        }
    }

    // Spawn a second child holding inherited pipes and verify shutdown clears everything.
    t.spawn(
        "shutdown-victim",
        &["/bin/sh", "-c", "(sleep 30) & printf R; wait"],
        60_000,
        300_000,
    );
    let victim_slot = *t.engine.id_to_slot.get("shutdown-victim").unwrap();
    let victim_pgid = t.engine.procs.get(&victim_slot).unwrap().pgid;
    t.engine.shutdown_all(true);
    assert!(t.engine.procs.is_empty());
    assert!(t.engine.id_to_slot.is_empty());
    assert!(t.engine.pending_reap.is_empty());
    assert!(t.engine.deadlines.is_empty());
    assert_eq!(t.engine.deadlines.heap_len(), 0);
    assert_eq!(t.engine.next_wait_timeout_ms(Instant::now()), None);
    // Ensure grandchild in victim's process group dies too.
    unsafe {
        libc::kill(-victim_pgid, libc::SIGKILL);
    }
}

#[test]
fn reap_retry_fallback_is_bounded_and_retires_on_exit() {
    assert_eq!(reap_retry_delay(0), Duration::from_millis(5));
    assert_eq!(reap_retry_delay(1), Duration::from_millis(10));
    assert_eq!(reap_retry_delay(2), Duration::from_millis(20));
    assert_eq!(reap_retry_delay(3), Duration::from_millis(25));
    assert_eq!(reap_retry_delay(10), Duration::from_millis(25));

    let mut t = TestEngine::new();
    t.spawn("fallback", &["/bin/cat"], 60_000, 300_000);
    let slot = *t.engine.id_to_slot.get("fallback").unwrap();
    let key = t.engine.procs.get(&slot).unwrap().timer_key(slot);
    let t0 = Instant::now();

    // Repeated mark_pending_reap must arm ReapRetry only once (no deadline starvation).
    t.engine.mark_pending_reap(slot, t0);
    let first_dl = t.engine.deadlines.next_deadline();
    assert_eq!(first_dl, Some(t0 + Duration::from_millis(5)));
    t.engine
        .mark_pending_reap(slot, t0 + Duration::from_millis(3));
    assert_eq!(t.engine.deadlines.next_deadline(), first_dl);
    assert_eq!(t.engine.deadlines.stale_len(), 0);

    // Child is still alive: ReapRetry fires and reschedules with bumped backoff.
    t.engine.process_timers(t0 + Duration::from_millis(5));
    assert_eq!(t.engine.timer_metrics.reap_retry_fires, 1);
    assert_eq!(t.engine.procs.get(&slot).unwrap().reap_retry_attempts, 1);
    assert_eq!(
        t.engine.deadlines.next_deadline(),
        Some(t0 + Duration::from_millis(15))
    );

    // Send EOF so child exits, then let fallback retry reap it.
    t.engine.procs.get_mut(&slot).unwrap().stdin_eof = true;
    t.engine.flush_stdin(slot);
    let wait_deadline = Instant::now() + Duration::from_secs(5);
    while !t.engine.procs.get(&slot).unwrap().is_exited() && Instant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(5));
        t.engine
            .process_timers(Instant::now() + Duration::from_millis(30));
    }
    assert!(t.engine.procs.get(&slot).unwrap().is_exited());
    assert!(!t.engine.pending_reap.contains(&slot));
    assert!(!t.engine.deadlines.cancel(key, ProcTimerKind::ReapRetry));
    assert_eq!(t.ack("fallback"), Ok(0));
    assert!(t.engine.deadlines.is_empty());
    assert_eq!(t.engine.deadlines.heap_len(), 0);
}

#[test]
fn stdin_barrier_children_all_exit_and_are_acknowledged() {
    const COUNT: usize = 24;
    let mut t = TestEngine::new();

    for i in 0..COUNT {
        let id = format!("barrier-{i}");
        t.spawn(
            &id,
            &[
                "/bin/sh",
                "-c",
                "IFS= read -r line; printf '%s\\n' \"$line\"",
            ],
            30_000,
            300_000,
        );
    }
    assert_eq!(t.engine.procs.len(), COUNT);
    assert_eq!(t.engine.deadlines.len(), COUNT);

    // Release all barrier children with their unique token line + EOF.
    for i in 0..COUNT {
        let id = format!("barrier-{i}");
        let slot = *t.engine.id_to_slot.get(&id).unwrap();
        let proc = t.engine.procs.get_mut(&slot).unwrap();
        proc.stdin_queue.extend(format!("go-{i}\n").into_bytes());
        proc.stdin_eof = true;
        t.engine.flush_stdin(slot);
    }

    let events = t.wait_for_exits(COUNT, Duration::from_secs(10));
    let mut stdout_by_id: HashMap<String, Vec<u8>> = HashMap::new();
    let mut exit_count = 0usize;
    for ev in &events {
        let id = field_str(ev, "id").unwrap().to_owned();
        match field_str(ev, "stream") {
            Some("stdout") => {
                if let Some(Reply::Bytes(b)) = field(ev, "data") {
                    stdout_by_id.entry(id).or_default().extend_from_slice(b);
                }
            }
            Some("exit") => {
                assert_eq!(field_i64(ev, "exit_code"), Some(0));
                assert_eq!(field_i64(ev, "signal"), Some(0));
                exit_count += 1;
            }
            _ => {}
        }
    }
    assert_eq!(exit_count, COUNT);
    for i in 0..COUNT {
        let id = format!("barrier-{i}");
        assert_eq!(
            stdout_by_id.get(&id).map(Vec::as_slice),
            Some(format!("go-{i}\n").as_bytes())
        );
        assert_eq!(t.ack(&id), Ok(0));
    }

    assert!(t.engine.procs.is_empty());
    assert!(t.engine.id_to_slot.is_empty());
    assert!(t.engine.pending_reap.is_empty());
    assert!(t.engine.deadlines.is_empty());
    assert_eq!(t.engine.deadlines.heap_len(), 0);
    assert_eq!(t.engine.next_wait_timeout_ms(Instant::now()), None);
}

#[test]
fn command_burst_coalesces_wakes_and_delivers_all_commands() {
    const BURST: usize = 64;
    let mut t = TestEngine::new();
    let mut replies = Vec::with_capacity(BURST);

    for i in 0..BURST {
        let (tx, rx) = mpsc::channel();
        let status = t.cmd_sender.send(PoolCmd::List { tx });
        if i == 0 {
            assert_eq!(status, SendStatus::Accepted(WakeWrite::Signaled));
        } else {
            assert_eq!(status, SendStatus::Accepted(WakeWrite::Coalesced));
        }
        replies.push(rx);
    }
    assert!(t.cmd_rx.is_pending());

    // One wake readiness event drains the entire burst without stranding any command.
    t.poll_once(Some(100));
    assert!(!t.cmd_rx.is_pending());
    for rx in replies {
        assert_eq!(rx.try_recv(), Ok(Reply::List(Vec::new())));
    }

    // After draining clears the pending bit, the next command signals again.
    let (tx, rx) = mpsc::channel();
    assert_eq!(
        t.cmd_sender.send(PoolCmd::List { tx }),
        SendStatus::Accepted(WakeWrite::Signaled)
    );
    t.poll_once(Some(100));
    assert_eq!(rx.try_recv(), Ok(Reply::List(Vec::new())));
    assert!(!t.cmd_rx.is_pending());
}

#[test]
fn wake_pipe_closed_deregisters_fd_without_hot_spin_and_exits_on_close() {
    // 1. Direct reactor check: WakePipeClosed deregisters the wake fd so subsequent
    //    waits block for the requested timeout instead of hot-spinning on EOF.
    let mut t = TestEngine::new();
    t.cmd_sender.close_write_fd();
    t.poll_once(Some(100));
    assert!(!t.wake_registered);

    let mut os_events = Vec::with_capacity(8);
    let started = Instant::now();
    let deadline = started + Duration::from_millis(40);
    let mut non_sigchld_wakeups = 0usize;
    while Instant::now() < deadline {
        let rem = duration_to_wait_ms(deadline.saturating_duration_since(Instant::now()));
        os_events.clear();
        t.engine.reactor.wait(&mut os_events, Some(rem)).unwrap();
        assert!(
            !os_events.iter().any(|ev| ev.token == TOKEN_WAKE),
            "wake fd should be deregistered after EOF, got {os_events:?}"
        );
        // Ignore unrelated process-wide SIGCHLD deliveries from parallel tests.
        let saw_sigchld = os_events.iter().any(|ev| ev.token == TOKEN_SIGCHLD);
        if saw_sigchld {
            t.engine.reactor.drain_sigchld();
        }
        if !saw_sigchld || os_events.len() > 1 {
            non_sigchld_wakeups += 1;
            assert!(
                non_sigchld_wakeups < 4,
                "reactor.wait returned {non_sigchld_wakeups} non-SIGCHLD times in {:?}: {os_events:?}",
                started.elapsed()
            );
        }
    }

    // Commands still drain cleanly even after the wake pipe write end closed.
    let (tx, rx) = mpsc::channel();
    assert_eq!(
        t.cmd_sender.send(PoolCmd::List { tx }),
        SendStatus::Accepted(WakeWrite::Closed)
    );
    let outcome = t.cmd_rx.drain_commands(false, |cmd| {
        t.engine.handle_cmd(cmd);
    });
    assert_eq!(outcome, DrainOutcome::WakePipeClosed);
    assert_eq!(rx.try_recv(), Ok(Reply::List(Vec::new())));

    // Dropping/shutting down the sender transitions cleanly to DrainOutcome::Closed.
    assert_eq!(t.cmd_sender.begin_shutdown(None), WakeWrite::Closed);
    assert_eq!(
        t.cmd_rx.drain_commands(false, |cmd| {
            t.engine.handle_cmd(cmd);
        }),
        DrainOutcome::Closed
    );

    // 2. End-to-end background thread check: survives wake-pipe EOF and exits cleanly.
    let (cmd_sender, mut cmd_rx) = wake_channel::<PoolCmd>().unwrap();
    let events = Arc::new((Mutex::new(EventQueue::new()), Condvar::new()));
    let worker = std::thread::spawn(move || run_pool_thread(&mut cmd_rx, events));

    let (tx1, rx1) = mpsc::channel();
    assert!(cmd_sender.send(PoolCmd::List { tx: tx1 }).is_accepted());
    assert_eq!(
        rx1.recv_timeout(Duration::from_secs(3)),
        Ok(Reply::List(Vec::new()))
    );

    cmd_sender.close_write_fd();
    let (tx2, rx2) = mpsc::channel();
    assert_eq!(
        cmd_sender.send(PoolCmd::List { tx: tx2 }),
        SendStatus::Accepted(WakeWrite::Closed)
    );
    assert_eq!(
        rx2.recv_timeout(Duration::from_secs(3)),
        Ok(Reply::List(Vec::new()))
    );

    assert_eq!(cmd_sender.begin_shutdown(None), WakeWrite::Closed);
    worker.join().unwrap();
}
