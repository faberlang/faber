use super::{
    SSH_HANDSHAKE_GRACE_SECS, SSH_INGRESS_HANDSHAKE_TIMEOUT_SECS, SSH_RETRY_BASE_MS,
    SSH_RETRY_MAX_MS, SSH_STABLE_LIVE_SECS, SshDialLifecycleState, SshLifecycleConfig,
    SshLifecycleTable,
};
use crate::TEST_LOCK;
use crate::channel::transport::ResolvedEndpoint;
use crate::mesh::names::auth::NameTrustConfig;
use crate::mesh::node::{
    MeshTimerKind, NodeState, PeerAdmission, spawn_node_instance,
    spawn_node_instance_with_ssh_lifecycle_test_config,
};
use crate::mesh::reset_handles;
use crate::mesh::ssh::client::{ChildLauncher, TestSupervisorConfig};
use crate::mesh::ssh::{
    MAX_PENDING_SSH_INGRESS_PER_PEER, SshClientFailure, SshDialProfile, SshLaunchPlan,
    SshSupervisorEvent,
};
use crate::mesh::types::NodeCmd;
use crate::reactor_wake::wake_channel;
use faber_channel_wire::protocol::{
    FrameKind, RawFrame, Value, encode_raw_frame, encode_value_vec,
};
use faber_channel_wire::reactor::Event;
use ring::signature::{self, KeyPair};
use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

fn sample_profile(host: &str) -> SshDialProfile {
    SshDialProfile::new(
        &format!("ssh://{host}:2222"),
        "mesh_lifecycle_test",
        "/var/empty/mesh-lifecycle-id",
        "/var/empty/mesh-lifecycle-known-hosts",
    )
    .expect("valid test SshDialProfile")
}

fn make_0700_dir(prefix: &str) -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in("/tmp")
        .unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

fn make_test_node_state(my_id: u16, admission: PeerAdmission) -> (tempfile::TempDir, NodeState) {
    let dir = make_0700_dir("fmesh-lc-");
    let primary_sock = dir
        .path()
        .join(format!("primary-{my_id}.sock"))
        .to_string_lossy()
        .into_owned();
    let mut state = NodeState::new_for_test(my_id, &ResolvedEndpoint::Unix(primary_sock)).unwrap();
    state.peer_admission = admission;
    (dir, state)
}

fn sh_cmd(script: &str) -> Command {
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c").arg(script);
    cmd
}

fn make_launcher<F>(f: F) -> Arc<dyn ChildLauncher>
where
    F: Fn(&SshLaunchPlan) -> Command + Send + Sync + 'static,
{
    Arc::new(f)
}

fn encode_hello_bytes(peer_id: u16, lsa_endpoints: bool, lsa_names: bool) -> Vec<u8> {
    let mut entries = vec![("kind".to_owned(), Value::Str("mesh".to_owned()))];
    if lsa_endpoints {
        entries.push(("lsa_endpoints".to_owned(), Value::Int(1)));
    }
    if lsa_names {
        entries.push(("lsa_names".to_owned(), Value::Int(1)));
    }
    entries.push(("node_id".to_owned(), Value::Int(i64::from(peer_id))));
    let frame = RawFrame {
        kind: FrameKind::Hello,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 0,
        deadline_ms: 0,
        route: String::new(),
        payload: encode_value_vec(&Value::Map(entries)),
    };
    let mut out = Vec::new();
    encode_raw_frame(&frame, &mut out).unwrap();
    out
}

fn wait_until<F: FnMut() -> bool>(timeout: Duration, mut pred: F, msg: &str) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(pred(), "timed out waiting for: {msg}");
}

fn assert_process_reaped(pid: i32, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        // SAFETY: probing liveness of previously owned child PID with signal 0.
        let rc = unsafe { libc::kill(pid, 0) };
        if rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "pid {pid} still alive after deadline"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

fn is_pid_reaped_immediately(pid: i32) -> bool {
    // SAFETY: probing liveness of previously owned child PID with signal 0.
    let rc = unsafe { libc::kill(pid, 0) };
    rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

fn mkfifo(path: &Path) {
    let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    // SAFETY: `c_path` is a valid NUL-terminated path for creating a 0600 FIFO.
    let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo failed: {}", io::Error::last_os_error());
}

fn set_fd_nonblocking(fd: std::os::unix::io::RawFd) {
    // SAFETY: toggling O_NONBLOCK on an open pipe/socket descriptor.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        assert!(flags >= 0);
        assert_eq!(libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK), 0);
    }
}

fn write_all_nonblocking(stream: &mut UnixStream, mut data: &[u8], timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while !data.is_empty() {
        match stream.write(data) {
            Ok(0) => panic!("unexpected zero write"),
            Ok(n) => data = &data[n..],
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                assert!(Instant::now() < deadline, "timed out writing to UnixStream");
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => panic!("write error: {err}"),
        }
    }
}

fn query_routes(node: &crate::mesh::types::NodeHandle) -> Value {
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Routes { tx }));
    rx.recv_timeout(Duration::from_secs(3)).unwrap()
}

fn find_route_entry<'a>(routes_val: &'a Value, route: &str) -> Option<&'a Value> {
    routes_val
        .get("routes")?
        .as_list()?
        .iter()
        .find(|entry| entry.get_str("route") == Some(route))
}

#[test]
fn exponential_backoff_curve_bounds_and_deterministic_jitter() {
    // 1. Exact unjittered exponential backoff curve: 250ms -> 500ms -> ... -> 30s cap.
    let unjittered = SshLifecycleConfig {
        jitter_pct: 0,
        ..SshLifecycleConfig::default()
    };
    let expected_ms = [
        250u64, 500, 1_000, 2_000, 4_000, 8_000, 16_000, 30_000, 30_000, 30_000,
    ];
    for (idx, &ms) in expected_ms.iter().enumerate() {
        let failure_count = u32::try_from(idx + 1).unwrap();
        assert_eq!(
            unjittered.compute_backoff_delay(42, 1, failure_count),
            Duration::from_millis(ms),
            "failure_count={failure_count}"
        );
    }

    // Overflow guard on huge failure counts stays capped at SSH_RETRY_MAX_MS.
    assert_eq!(
        unjittered.compute_backoff_delay(42, 1, u32::MAX),
        Duration::from_millis(SSH_RETRY_MAX_MS)
    );

    // 2. Default ±20% deterministic jitter stays strictly bounded within
    //    [max(200ms, 0.8 * nominal), min(1.2 * nominal, 30s)] and is reproducible.
    let mut table = SshLifecycleTable::new();
    let t0 = Instant::now();
    let mut now = t0;
    let mut observed_delays = Vec::new();
    for step in 1u32..=10 {
        let attempt_id = u64::from(step);
        let dl = table.dial_deadline_at(10, now);
        assert_eq!(dl - now, Duration::from_secs(10 + SSH_HANDSHAKE_GRACE_SECS));
        table.on_dial_launched(256, 1, attempt_id, dl);
        assert!(table.on_dial_failed(256, 1, attempt_id, now));

        let next = table.next_deadline().expect("retry deadline armed");
        let delay = next - now;
        assert!(
            delay >= Duration::from_millis(200),
            "step {step} delay {delay:?} must never enter 10ms retry loop"
        );
        assert!(
            delay <= Duration::from_millis(SSH_RETRY_MAX_MS),
            "step {step} delay {delay:?} exceeded max cap"
        );

        let nominal_ms = SSH_RETRY_BASE_MS
            .saturating_mul(1u64 << step.saturating_sub(1).min(30))
            .min(SSH_RETRY_MAX_MS);
        let min_bound = Duration::from_millis((nominal_ms * 80) / 100);
        let max_bound = Duration::from_millis(((nominal_ms * 120) / 100).min(SSH_RETRY_MAX_MS));
        assert!(
            delay >= min_bound && delay <= max_bound,
            "step {step}: delay {delay:?} outside [{min_bound:?}, {max_bound:?}]"
        );
        observed_delays.push(delay);

        // Advance controlled Instant to retry_at without sleeping!
        now = next;
        let actions = table.take_expired(now);
        assert_eq!(actions.due_retries, vec![(256, 1)]);
        assert!(table.next_deadline().is_none());
    }

    // Replaying with the same config produces the exact same deterministic sequence.
    let mut replay = SshLifecycleTable::new();
    let mut replay_now = t0;
    for (idx, &expected) in observed_delays.iter().enumerate() {
        let step = u64::try_from(idx + 1).unwrap();
        let dl = replay.dial_deadline_at(10, replay_now);
        replay.on_dial_launched(256, 1, step, dl);
        assert!(replay.on_dial_failed(256, 1, step, replay_now));
        let next = replay.next_deadline().unwrap();
        assert_eq!(next - replay_now, expected);
        replay_now = next;
        let actions = replay.take_expired(replay_now);
        assert_eq!(actions.due_retries, vec![(256, 1)]);
    }
}

#[test]
fn stable_live_interval_resets_backoff_while_fast_flaps_advance_it() {
    let mut cfg = SshLifecycleConfig::default();
    cfg.jitter_pct = 0;
    let mut table = SshLifecycleTable::with_config(cfg);

    let t0 = Instant::now();
    // Fail twice -> failure_count = 2 -> 500ms backoff.
    table.on_dial_launched(7, 1, 1, t0 + Duration::from_secs(15));
    assert!(table.on_dial_failed(7, 1, 1, t0));
    assert_eq!(table.next_deadline(), Some(t0 + Duration::from_millis(250)));
    let t1 = t0 + Duration::from_millis(250);
    assert_eq!(table.take_expired(t1).due_retries, vec![(7, 1)]);

    table.on_dial_launched(7, 1, 2, t1 + Duration::from_secs(15));
    assert!(table.on_dial_failed(7, 1, 2, t1));
    assert_eq!(table.next_deadline(), Some(t1 + Duration::from_millis(500)));
    let t2 = t1 + Duration::from_millis(500);
    assert_eq!(table.take_expired(t2).due_retries, vec![(7, 1)]);

    // Attempt 3 establishes Live, then fast-flaps after 29s (< 30s stable interval).
    table.on_dial_launched(7, 1, 3, t2 + Duration::from_secs(15));
    assert!(table.on_dial_established(7, 1, 3, 100, t2));
    // Healthy link has zero periodic wake deadlines!
    assert_eq!(table.next_deadline(), None);

    let t_flap = t2 + Duration::from_secs(SSH_STABLE_LIVE_SECS - 1);
    assert!(table.on_dial_failed(7, 1, 3, t_flap));
    assert_eq!(table.dial_state(7).unwrap().failure_count, 3);
    assert_eq!(
        table.next_deadline(),
        Some(t_flap + Duration::from_millis(1_000))
    );

    let t3 = t_flap + Duration::from_millis(1_000);
    assert_eq!(table.take_expired(t3).due_retries, vec![(7, 1)]);

    // Attempt 4 stays Live for exact SSH_STABLE_LIVE_SECS (30s) -> resets backoff to 250ms!
    table.on_dial_launched(7, 1, 4, t3 + Duration::from_secs(15));
    assert!(table.on_dial_established(7, 1, 4, 101, t3));
    assert_eq!(table.next_deadline(), None);

    let t_stable = t3 + Duration::from_secs(SSH_STABLE_LIVE_SECS);
    assert!(table.on_dial_failed(7, 1, 4, t_stable));
    assert_eq!(table.dial_state(7).unwrap().failure_count, 1);
    assert_eq!(
        table.next_deadline(),
        Some(t_stable + Duration::from_millis(250))
    );
}

#[test]
fn high_u16_peer_ids_sharing_low_u8_bits_are_tracked_independently() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(10, PeerAdmission::DesiredOnly);
    let mut cfg = SshLifecycleConfig::default();
    cfg.jitter_pct = 0;
    state.ssh_lifecycle = SshLifecycleTable::with_config(cfg);

    let peers = [256u16, 257, 512, 65535];
    let mut attempt_ids = Vec::new();
    let t0 = Instant::now();
    for (idx, &pid) in peers.iter().enumerate() {
        let profile = sample_profile(&format!("peer-{pid}.example"));
        let outcome = state.configure_ssh_dial(pid, profile).unwrap();
        let gen_id = outcome.generation();
        let (alloc_gen, att) = state.ssh_policies.allocate_attempt(pid).unwrap();
        assert_eq!(alloc_gen, gen_id);
        let dl = t0 + Duration::from_secs(10 + u64::try_from(idx).unwrap());
        state.ssh_lifecycle.on_dial_launched(pid, gen_id, att, dl);
        attempt_ids.push((pid, gen_id, att, dl));
    }
    state.sync_ssh_lifecycle_timer();
    assert_eq!(state.ssh_lifecycle.next_deadline(), Some(attempt_ids[0].3));

    // Fail peer 256 (low u8 == 0) while keeping peer 512 (low u8 == 0) InFlight!
    // Peer 257 (low u8 == 1) and 65535 (low u8 == 255) also stay independent.
    state.on_ssh_dial_attempt_ended(
        256,
        attempt_ids[0].1,
        attempt_ids[0].2,
        None,
        t0 + Duration::from_millis(10),
    );
    assert_eq!(
        state.ssh_lifecycle.dial_state(256).unwrap().failure_count,
        1
    );
    assert!(matches!(
        state.ssh_lifecycle.dial_state(256).unwrap().state,
        SshDialLifecycleState::RetryWait { .. }
    ));
    assert!(matches!(
        state.ssh_lifecycle.dial_state(512).unwrap().state,
        SshDialLifecycleState::InFlight { .. }
    ));
    assert!(matches!(
        state.ssh_lifecycle.dial_state(257).unwrap().state,
        SshDialLifecycleState::InFlight { .. }
    ));
    assert!(matches!(
        state.ssh_lifecycle.dial_state(65535).unwrap().state,
        SshDialLifecycleState::InFlight { .. }
    ));

    // Establish peer 65535 Live while 512 expires on handshake deadline.
    let (live_stream, _peer_live) = UnixStream::pair().unwrap();
    live_stream.set_nonblocking(true).unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 65535,
        generation: attempt_ids[3].1,
        attempt_id: attempt_ids[3].2,
        stream: live_stream,
    });
    let live_cid = *state.conns.keys().next().unwrap();
    assert!(state.ssh_lifecycle.on_dial_established(
        65535,
        attempt_ids[3].1,
        attempt_ids[3].2,
        live_cid,
        t0 + Duration::from_millis(20),
    ));

    // Advance past peer 512's deadline: only peer 512 expires (peer 256 already retried at +260ms,
    // wait: let's fire at t0 + 12s to expire 512's deadline while 257's 11s also expires!).
    // First expire 256's retry at t0 + 260ms.
    assert!(state.ssh_lifecycle.dial_state(256).is_some());
    state.fire_expired_timers_at(t0 + Duration::from_millis(260), 1);
    assert!(matches!(
        state.ssh_lifecycle.dial_state(256).unwrap().state,
        SshDialLifecycleState::InFlight { .. }
    ));
    assert_eq!(
        state.ssh_lifecycle.dial_state(256).unwrap().failure_count,
        1
    );
    assert_eq!(
        state.ssh_lifecycle.dial_state(512).unwrap().failure_count,
        0
    );

    // Now expire 512's handshake deadline (t0 + 12s) without disturbing 65535 (Live)!
    state.fire_expired_timers_at(attempt_ids[2].3, 2);
    assert_eq!(
        state.ssh_lifecycle.dial_state(512).unwrap().failure_count,
        1
    );
    assert!(matches!(
        state.ssh_lifecycle.dial_state(65535).unwrap().state,
        SshDialLifecycleState::Live { .. }
    ));
}

#[test]
fn deduplicates_eof_exited_and_handshake_deadline_for_same_attempt() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(1, PeerAdmission::DesiredOnly);
    let mut cfg = SshLifecycleConfig::default();
    cfg.jitter_pct = 0;
    state.ssh_lifecycle = SshLifecycleTable::with_config(cfg);

    let t0 = Instant::now();
    let profile = sample_profile("dedup.example");
    let gen1 = state.configure_ssh_dial(2, profile).unwrap().generation();
    let (_, att1) = state.ssh_policies.allocate_attempt(2).unwrap();
    let dl1 = t0 + Duration::from_secs(15);
    state.ssh_lifecycle.on_dial_launched(2, gen1, att1, dl1);

    let (node_stream, peer_stream) = UnixStream::pair().unwrap();
    node_stream.set_nonblocking(true).unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 2,
        generation: gen1,
        attempt_id: att1,
        stream: node_stream,
    });
    let cid1 = *state.conns.keys().next().unwrap();
    assert_eq!(
        state.ssh_lifecycle.dial_state(2).unwrap().state,
        SshDialLifecycleState::InFlight {
            attempt_id: att1,
            cid: Some(cid1),
            handshake_deadline: dl1,
        }
    );

    // 1. Socket EOF arrives first -> drop_conn -> failure_count = 1, RetryWait scheduled.
    drop(peer_stream);
    state.dispatch_event_for_test(&Event::readable(cid1, true));
    assert!(!state.conns.contains_key(&cid1));
    assert_eq!(state.ssh_lifecycle.dial_state(2).unwrap().failure_count, 1);
    let retry_1 = match state.ssh_lifecycle.dial_state(2).unwrap().state {
        SshDialLifecycleState::RetryWait { retry_at } => retry_at,
        ref other => panic!("expected RetryWait, got {other:?}"),
    };

    // 2. Child Exited arrives next for the exact same attempt -> must be NO-OP!
    state.handle_ssh_event_for_test(SshSupervisorEvent::Exited {
        peer_id: 2,
        generation: gen1,
        attempt_id: att1,
        code: Some(255),
        signal: None,
        reason: SshClientFailure::AuthFailed,
    });
    assert_eq!(state.ssh_lifecycle.dial_state(2).unwrap().failure_count, 1);
    assert_eq!(
        state.ssh_lifecycle.dial_state(2).unwrap().state,
        SshDialLifecycleState::RetryWait { retry_at: retry_1 }
    );

    // 3. No 10ms RetryPeers timer is armed; advancing by 10ms launches nothing!
    assert!(!state.retry_timer_armed);
    state.fire_expired_timers_at(t0 + Duration::from_millis(10), 1);
    assert_eq!(
        state.ssh_lifecycle.dial_state(2).unwrap().state,
        SshDialLifecycleState::RetryWait { retry_at: retry_1 }
    );

    // 4. Advance to retry_1 -> launches attempt 2 (only one attempt!).
    state.fire_expired_timers_at(retry_1, 2);
    let att2 = state
        .ssh_policies
        .get(2)
        .unwrap()
        .active_attempt_id
        .unwrap();
    assert_ne!(att2, att1);
    let dl2 = match state.ssh_lifecycle.dial_state(2).unwrap().state {
        SshDialLifecycleState::InFlight {
            attempt_id,
            handshake_deadline,
            ..
        } => {
            assert_eq!(attempt_id, att2);
            handshake_deadline
        }
        ref other => panic!("expected InFlight for att2, got {other:?}"),
    };

    // 5. Late Exited and late Failed for att1 cannot touch att2!
    state.handle_ssh_event_for_test(SshSupervisorEvent::Exited {
        peer_id: 2,
        generation: gen1,
        attempt_id: att1,
        code: Some(1),
        signal: None,
        reason: SshClientFailure::ProcessExited,
    });
    state.handle_ssh_event_for_test(SshSupervisorEvent::Failed {
        peer_id: 2,
        generation: gen1,
        attempt_id: att1,
        reason: SshClientFailure::Cancelled,
    });
    assert_eq!(
        state.ssh_policies.get(2).unwrap().active_attempt_id,
        Some(att2)
    );
    assert_eq!(state.ssh_lifecycle.dial_state(2).unwrap().failure_count, 1);

    // 6. Now test deadline firing FIRST before EOF/Exited for att2!
    let (node_stream2, mut peer_stream2) = UnixStream::pair().unwrap();
    node_stream2.set_nonblocking(true).unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 2,
        generation: gen1,
        attempt_id: att2,
        stream: node_stream2,
    });
    let cid2 = *state.conns.keys().next().unwrap();
    // Peer stays silent until handshake_deadline expires.
    state.fire_expired_timers_at(dl2, 3);
    assert!(!state.conns.contains_key(&cid2));
    assert_eq!(state.ssh_policies.get(2).unwrap().active_attempt_id, None);
    assert_eq!(state.ssh_lifecycle.dial_state(2).unwrap().failure_count, 2);
    // Remote peer sees EOF after draining any buffered outbound Hello frame.
    let mut probe = [0u8; 64];
    loop {
        if peer_stream2.read(&mut probe).unwrap() == 0 {
            break;
        }
    }
    // Subsequent Exited for att2 is deduplicated!
    state.handle_ssh_event_for_test(SshSupervisorEvent::Exited {
        peer_id: 2,
        generation: gen1,
        attempt_id: att2,
        code: Some(0),
        signal: Some(15),
        reason: SshClientFailure::Cancelled,
    });
    assert_eq!(state.ssh_lifecycle.dial_state(2).unwrap().failure_count, 2);
}

#[test]
fn silent_inbound_ssh_ingress_helper_times_out_and_frees_slots() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (dir, mut state) = make_test_node_state(0, PeerAdmission::DesiredOnly);
    let ingress_sock = dir.path().join("ingress-silent.sock");
    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AcceptLinkSsh {
        peer_id: 9,
        socket_path: ingress_sock.clone(),
        tx,
    });
    assert_eq!(rx.recv().unwrap(), Ok(true));
    let token = state.ssh_ingress.get_by_peer(9).unwrap().token;

    // Fill all MAX_PENDING_SSH_INGRESS_PER_PEER slots with silent helpers.
    let mut silent_clients = Vec::new();
    for _ in 0..MAX_PENDING_SSH_INGRESS_PER_PEER {
        let s = UnixStream::connect(&ingress_sock).unwrap();
        s.set_nonblocking(true).unwrap();
        silent_clients.push(s);
    }
    state.dispatch_event_for_test(&Event::readable(token, false));
    assert_eq!(state.conns.len(), MAX_PENDING_SSH_INGRESS_PER_PEER);
    assert_eq!(
        state.ssh_lifecycle.pending_ingress_count(),
        MAX_PENDING_SSH_INGRESS_PER_PEER
    );

    // Before deadline (t + 5s), silent helpers remain pending.
    let dl = state.ssh_lifecycle.next_deadline().unwrap();
    assert!(
        dl.saturating_duration_since(Instant::now())
            <= Duration::from_secs(SSH_INGRESS_HANDSHAKE_TIMEOUT_SECS)
    );
    state.fire_expired_timers_at(dl - Duration::from_secs(1), 1);
    assert_eq!(state.conns.len(), MAX_PENDING_SSH_INGRESS_PER_PEER);

    // Past ingress handshake deadline (10s), all silent helpers are dropped and slots freed!
    state.fire_expired_timers_at(dl, 2);
    assert!(state.conns.is_empty());
    assert_eq!(state.ssh_lifecycle.pending_ingress_count(), 0);
    assert_eq!(state.ssh_lifecycle.next_deadline(), None);
    for client in &mut silent_clients {
        let mut buf = [0u8; 8];
        assert_eq!(client.read(&mut buf).unwrap(), 0);
    }

    // Legitimate helper can now connect and complete Hello immediately!
    let mut good_client = UnixStream::connect(&ingress_sock).unwrap();
    state.dispatch_event_for_test(&Event::readable(token, false));
    assert_eq!(state.conns.len(), 1);
    assert_eq!(state.ssh_lifecycle.pending_ingress_count(), 1);
    good_client
        .write_all(&encode_hello_bytes(9, true, true))
        .unwrap();
    let good_cid = *state.conns.keys().next().unwrap();
    state.dispatch_event_for_test(&Event::readable(good_cid, false));
    assert_eq!(state.peer_to_conn.get(&9), Some(&good_cid));
    assert_eq!(state.ssh_lifecycle.pending_ingress_count(), 0);
    assert_eq!(state.ssh_lifecycle.next_deadline(), None);

    // Ingress policy and listener stay completely intact.
    assert!(state.ssh_ingress.has_peer(9));
}

#[test]
fn drop_link_and_immediate_readd_isolate_generations_from_stale_timers_and_events() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(1, PeerAdmission::DesiredOnly);
    state.ssh_supervisor = crate::mesh::ssh::LazySshSupervisor::with_test_config(
        None,
        TestSupervisorConfig {
            launcher: Some(make_launcher(|_| sh_cmd("exec sleep 30"))),
            cancel_grace: Duration::from_millis(20),
        },
    );

    // Generation 1: AddLinkSsh -> Started -> fail -> RetryWait armed.
    let (tx1, rx1) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 4,
        profile: sample_profile("gen1.example"),
        tx: tx1,
    });
    assert_eq!(rx1.recv().unwrap(), Ok(true));
    let gen1 = state.ssh_policies.get(4).unwrap().generation;
    let att1 = state
        .ssh_policies
        .get(4)
        .unwrap()
        .active_attempt_id
        .unwrap();

    // Simulate failure on gen1 to enter RetryWait with failure_count = 1.
    let t_fail = Instant::now();
    state.on_ssh_dial_attempt_ended(4, gen1, att1, None, t_fail);
    assert_eq!(state.ssh_lifecycle.dial_state(4).unwrap().failure_count, 1);
    let gen1_retry_at = match state.ssh_lifecycle.dial_state(4).unwrap().state {
        SshDialLifecycleState::RetryWait { retry_at } => retry_at,
        ref other => panic!("expected RetryWait, got {other:?}"),
    };

    // DropLink removes lifecycle state & disarms timer, then immediately re-add with gen2!
    let (dtx, drx) = mpsc::channel();
    state.handle_cmd(NodeCmd::DropLink {
        peer_id: 4,
        tx: dtx,
    });
    assert!(drx.recv().unwrap());
    assert!(state.ssh_lifecycle.is_empty());
    assert!(!state.ssh_lifecycle_timer_armed);

    let (tx2, rx2) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 4,
        profile: sample_profile("gen2.example"),
        tx: tx2,
    });
    assert_eq!(rx2.recv().unwrap(), Ok(true));
    let gen2 = state.ssh_policies.get(4).unwrap().generation;
    let att2 = state
        .ssh_policies
        .get(4)
        .unwrap()
        .active_attempt_id
        .unwrap();
    assert!(gen2 > gen1);
    assert!(att2 > att1);
    assert_eq!(state.ssh_lifecycle.dial_state(4).unwrap().generation, gen2);
    assert_eq!(state.ssh_lifecycle.dial_state(4).unwrap().failure_count, 0);

    // Late Started / Exited / Failed / drop from gen1 MUST NOT disturb gen2!
    let (stale_stream, mut stale_peer) = UnixStream::pair().unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 4,
        generation: gen1,
        attempt_id: att1,
        stream: stale_stream,
    });
    let mut buf = [0u8; 8];
    assert_eq!(stale_peer.read(&mut buf).unwrap(), 0);
    state.handle_ssh_event_for_test(SshSupervisorEvent::Exited {
        peer_id: 4,
        generation: gen1,
        attempt_id: att1,
        code: Some(1),
        signal: None,
        reason: SshClientFailure::ProcessExited,
    });
    state.on_ssh_dial_attempt_ended(4, gen1, att1, None, t_fail);

    // Advancing past gen1's old retry timestamp cannot disturb gen2's InFlight attempt!
    state.fire_expired_timers_at(gen1_retry_at + Duration::from_millis(10), 1);
    assert_eq!(state.ssh_policies.get(4).unwrap().generation, gen2);
    assert_eq!(
        state.ssh_policies.get(4).unwrap().active_attempt_id,
        Some(att2)
    );
    assert!(matches!(
        state.ssh_lifecycle.dial_state(4).unwrap().state,
        SshDialLifecycleState::InFlight {
            attempt_id,
            ..
        } if attempt_id == att2
    ));

    let (stx, srx) = mpsc::channel();
    state.handle_cmd(NodeCmd::Stop { tx: stx });
    srx.recv().unwrap();
}

#[test]
fn ordinary_retry_name_renew_and_route_withdrawal_progress_alongside_ssh_lifecycle() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (dir, mut state) = make_test_node_state(1, PeerAdmission::DesiredOnly);
    let mut lc_cfg = SshLifecycleConfig::default();
    lc_cfg.jitter_pct = 0;
    state.ssh_lifecycle = SshLifecycleTable::with_config(lc_cfg);
    state.ssh_supervisor = crate::mesh::ssh::LazySshSupervisor::with_test_config(
        None,
        TestSupervisorConfig {
            launcher: Some(make_launcher(|_| sh_cmd("exec sleep 30"))),
            cancel_grace: Duration::from_millis(20),
        },
    );

    // Configure Names so NameRenew timer is armed.
    let seed = [11u8; 32];
    let pub_key: [u8; 32] = signature::Ed25519KeyPair::from_seed_unchecked(&seed)
        .unwrap()
        .public_key()
        .as_ref()
        .try_into()
        .unwrap();
    let mut pins = BTreeMap::new();
    pins.insert(1, pub_key);
    state
        .configure_names_at(
            NameTrustConfig {
                scope_id: "coexist".to_owned(),
                epoch: 1,
                local_origin: 1,
                signing_seed: seed,
                directory_key: [22u8; 32],
                pins,
            },
            1_000_000,
        )
        .unwrap();
    let (ntx, nrx) = mpsc::channel();
    state.handle_cmd(NodeCmd::SetNames {
        primary: "alpha".to_owned(),
        aliases: Vec::new(),
        tx: ntx,
    });
    nrx.recv().unwrap().unwrap();
    state.originate_my_lsa_at(None, Instant::now(), 1_000_000);
    let renew_due = state.names.renewal_due().expect("name renew armed");

    // Configure ordinary peer 2 (will fail connect -> arms RetryPeers 10ms) and SSH peer 3.
    let dead_plain = dir
        .path()
        .join("missing-plain.sock")
        .to_string_lossy()
        .into_owned();
    let (ptx, prx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLink {
        peer_id: 2,
        target: ResolvedEndpoint::Unix(dead_plain),
        tls: None,
        headers: Vec::new(),
        tx: ptx,
    });
    assert_eq!(prx.recv().unwrap(), Ok(true));
    assert!(state.retry_timer_armed);

    // Add route and withdraw it later.
    let (rtx, rrx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddRoute {
        route: "temp.svc".to_owned(),
        tx: rtx,
    });
    assert!(rrx.recv().unwrap());
    assert!(state.best_routes.contains_key("temp.svc"));

    let (stx, srx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 3,
        profile: sample_profile("coexist.example"),
        tx: stx,
    });
    assert_eq!(srx.recv().unwrap(), Ok(true));
    assert!(state.ssh_lifecycle_timer_armed);

    // Both RetryPeers, NameRenew, and SshLifecycle timers are simultaneously live in DeadlineHeap.
    let t_now = Instant::now();
    // Advance 15ms: RetryPeers fires cleanly while SSH lifecycle does not enter a 10ms loop!
    state.fire_expired_timers_at(t_now + Duration::from_millis(15), 1_000_015);
    assert!(state.retry_timer_armed);
    assert!(matches!(
        state.ssh_lifecycle.dial_state(3).unwrap().state,
        SshDialLifecycleState::InFlight { .. }
    ));

    // Withdraw local route: immediate withdrawal works.
    let (rmtx, rmrx) = mpsc::channel();
    state.handle_cmd(NodeCmd::RemoveRoute {
        route: "temp.svc".to_owned(),
        tx: rmtx,
    });
    assert!(rmrx.recv().unwrap());
    assert!(!state.best_routes.contains_key("temp.svc"));

    // Fire NameRenew: re-originates LSA and updates renewal_due!
    let prev_seq = state.my_lsa_seq;
    state.fire_expired_timers_at(renew_due, 2_000_000);
    assert!(state.my_lsa_seq > prev_seq);
    assert_ne!(state.names.renewal_due(), Some(renew_due));

    assert_ne!(MeshTimerKind::SshLifecycle, MeshTimerKind::RetryPeers);
    let (stop_tx, stop_rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::Stop { tx: stop_tx });
    stop_rx.recv().unwrap();
}

#[test]
fn failed_auth_and_missing_subsystem_back_off_without_10ms_loop_or_tcp_fallback() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();

    let dir = make_0700_dir("fmesh-lc-backoff-");
    let sock = dir.path().join("node.sock").to_string_lossy().into_owned();
    let launch_count = Arc::new(AtomicUsize::new(0));
    let launch_count_cb = Arc::clone(&launch_count);

    let mut lc_cfg = SshLifecycleConfig::default();
    lc_cfg.retry_base = Duration::from_millis(150);
    lc_cfg.retry_max = Duration::from_millis(600);
    lc_cfg.jitter_pct = 0;

    let node = spawn_node_instance_with_ssh_lifecycle_test_config(
        1,
        ResolvedEndpoint::Unix(sock),
        Vec::new(),
        false,
        TestSupervisorConfig {
            launcher: Some(make_launcher(move |_| {
                let n = launch_count_cb.fetch_add(1, Ordering::SeqCst);
                if n % 2 == 0 {
                    sh_cmd("echo 'Permission denied (publickey).' >&2; exit 255")
                } else {
                    sh_cmd("echo 'subsystem request failed on channel 0' >&2; exit 255")
                }
            })),
            cancel_grace: Duration::from_millis(20),
        },
        lc_cfg,
    )
    .unwrap();

    assert_eq!(
        node.add_link_ssh(2, sample_profile("auth-fail.example")),
        Ok(true)
    );

    // Wait for initial launch (1), then observe 120ms: backoff is 150ms, so NO 10ms retry storm!
    wait_until(
        Duration::from_secs(2),
        || launch_count.load(Ordering::SeqCst) >= 1,
        "initial SSH launch",
    );
    thread::sleep(Duration::from_millis(100));
    let count_before_backoff = launch_count.load(Ordering::SeqCst);
    assert_eq!(
        count_before_backoff, 1,
        "must not spin in 10ms retry loop after SSH failure"
    );

    // Wait past 150ms first backoff -> launch 2 happens, then 300ms -> launch 3 happens.
    wait_until(
        Duration::from_secs(2),
        || launch_count.load(Ordering::SeqCst) >= 3,
        "exponential backoff launches progressed",
    );

    // No routes appeared and no TCP/plaintext fallback is permitted.
    assert!(find_route_entry(&query_routes(&node), "any.route").is_none());
    let (plain_tx, plain_rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::AddLink {
        peer_id: 2,
        target: ResolvedEndpoint::Unix("/var/empty/ignored.sock".to_owned()),
        tls: None,
        headers: Vec::new(),
        tx: plain_tx,
    }));
    assert!(
        plain_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .is_err()
    );

    node.stop();
    reset_handles();
}

#[test]
fn kill_ssh_child_while_streaming_emits_single_disconnect_and_reconnects_over_ssh() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();

    let dir = make_0700_dir("fmesh-lc-kill-");
    let init_sock = dir.path().join("init.sock").to_string_lossy().into_owned();
    let resp_sock = dir.path().join("resp.sock").to_string_lossy().into_owned();
    let ingress_sock = dir.path().join("ssh-ingress.sock");
    let pid_file = dir.path().join("ssh-child.pid");

    let launch_count = Arc::new(AtomicUsize::new(0));
    let launch_count_cb = Arc::clone(&launch_count);
    let dir_path = dir.path().to_path_buf();
    let pid_file_cb = pid_file.clone();

    let mut lc_cfg = SshLifecycleConfig::default();
    lc_cfg.retry_base = Duration::from_millis(80);
    lc_cfg.retry_max = Duration::from_millis(320);
    lc_cfg.jitter_pct = 0;

    let initiator = spawn_node_instance_with_ssh_lifecycle_test_config(
        1,
        ResolvedEndpoint::Unix(init_sock),
        Vec::new(),
        false,
        TestSupervisorConfig {
            launcher: Some(make_launcher(move |_| {
                let attempt = launch_count_cb.fetch_add(1, Ordering::SeqCst) + 1;
                let to_bridge = dir_path.join(format!("to-{attempt}.fifo"));
                let from_bridge = dir_path.join(format!("from-{attempt}.fifo"));
                let script = format!(
                    "echo $$ > '{}'\nexec 3<&0\ncat <&3 > '{}' & p1=$!\ncat '{}' & p2=$!\ntrap 'kill \"$p1\" \"$p2\" 2>/dev/null; wait; exit 0' TERM INT\nwait \"$p2\"\nkill \"$p1\" 2>/dev/null\nwait \"$p1\" 2>/dev/null\n",
                    pid_file_cb.display(),
                    to_bridge.display(),
                    from_bridge.display(),
                );
                sh_cmd(&script)
            })),
            cancel_grace: Duration::from_millis(30),
        },
        lc_cfg,
    )
    .unwrap();

    let responder = spawn_node_instance(
        2,
        ResolvedEndpoint::Unix(resp_sock),
        vec!["svc.stream".to_owned(), "svc.rpc".to_owned()],
        None,
        None,
    )
    .unwrap();
    assert_eq!(responder.accept_link_ssh(1, ingress_sock.clone()), Ok(true));

    // Helper thread bridging attempt 1 and attempt 2 FIFOs to responder's SSH ingress socket.
    let stop_bridge = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop_bridge);
    let bridge_dir = dir.path().to_path_buf();
    let bridge_ingress = ingress_sock.clone();
    for attempt in 1..=2usize {
        mkfifo(&bridge_dir.join(format!("to-{attempt}.fifo")));
        mkfifo(&bridge_dir.join(format!("from-{attempt}.fifo")));
    }
    let bridge_join = thread::spawn(move || {
        for attempt in 1..=2usize {
            if stop_flag.load(Ordering::Acquire) {
                break;
            }
            let to_fifo = bridge_dir.join(format!("to-{attempt}.fifo"));
            let from_fifo = bridge_dir.join(format!("from-{attempt}.fifo"));
            let Ok(mut child_out) = std::fs::OpenOptions::new().read(true).open(&to_fifo) else {
                break;
            };
            let Ok(mut child_in) = std::fs::OpenOptions::new().write(true).open(&from_fifo) else {
                break;
            };
            set_fd_nonblocking(child_out.as_raw_fd());
            let Ok(mut ingress) = UnixStream::connect(&bridge_ingress) else {
                break;
            };
            set_fd_nonblocking(ingress.as_raw_fd());

            let mut buf = [0u8; 8192];
            while !stop_flag.load(Ordering::Acquire) {
                let mut active = false;
                match child_out.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        active = true;
                        write_all_nonblocking(&mut ingress, &buf[..n], Duration::from_secs(2));
                    }
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) => {}
                    Err(_) => break,
                }
                match ingress.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        active = true;
                        if child_in.write_all(&buf[..n]).is_err() {
                            break;
                        }
                        drop(child_in.flush());
                    }
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) => {}
                    Err(_) => break,
                }
                if !active {
                    thread::sleep(Duration::from_millis(2));
                }
            }
        }
    });

    assert_eq!(
        initiator.add_link_ssh(2, sample_profile("kill-stream.example")),
        Ok(true)
    );
    wait_until(
        Duration::from_secs(5),
        || find_route_entry(&query_routes(&initiator), "svc.stream").is_some(),
        "initial SSH link up",
    );

    // Open a stream AND send an async call that responder holds open.
    let (open_tx, open_rx) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::Open {
        route: "svc.stream".to_owned(),
        payload: Value::Str("open-1".to_owned()),
        tx: open_tx,
    }));
    let stream_id = open_rx
        .recv_timeout(Duration::from_secs(3))
        .unwrap()
        .unwrap();
    assert!(initiator.send_cmd(NodeCmd::CallAsync {
        req_id: 77,
        route: "svc.rpc".to_owned(),
        payload: Value::Str("hold-rpc".to_owned()),
    }));

    // Wait until responder sees both requests before killing the SSH child.
    let mut seen_reqs = 0usize;
    let req_deadline = Instant::now() + Duration::from_secs(3);
    while seen_reqs < 2 && Instant::now() < req_deadline {
        for ev in responder.next_events_filtered(20, 8, true) {
            if ev.get_str("kind") == Some("request") {
                seen_reqs += 1;
            }
        }
    }
    assert_eq!(seen_reqs, 2);

    let pid_1: i32 = std::fs::read_to_string(&pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    // SAFETY: terminating our own test SSH bridge child process with SIGKILL.
    unsafe {
        libc::kill(pid_1, libc::SIGKILL);
    }

    // Verify SINGLE peer_disconnected terminal event for BOTH the stream and the RPC,
    // and ZERO automatic replay on responder!
    let mut stream_errs = 0usize;
    let mut call_errs = 0usize;
    let ev_deadline = Instant::now() + Duration::from_secs(3);
    while (stream_errs == 0 || call_errs == 0) && Instant::now() < ev_deadline {
        for ev in initiator.next_events_filtered(20, 16, false) {
            if ev.get_str("kind") == Some("error")
                && ev.get_i64("stream_id") == Some(stream_id)
                && ev.get_str("error") == Some("peer_disconnected")
            {
                stream_errs += 1;
            }
            if ev.get_str("kind") == Some("reply")
                && ev.get_i64("req_id") == Some(77)
                && ev.get_bool("ok") == Some(false)
                && ev.get_str("error") == Some("peer_disconnected")
            {
                call_errs += 1;
            }
        }
    }
    assert_eq!(
        stream_errs, 1,
        "must emit single peer_disconnected for stream"
    );
    assert_eq!(call_errs, 1, "must emit single peer_disconnected for call");

    // SSH lifecycle reconnects automatically over SSH (attempt 2) and routes heal!
    wait_until(
        Duration::from_secs(5),
        || {
            launch_count.load(Ordering::SeqCst) >= 2
                && find_route_entry(&query_routes(&initiator), "svc.rpc").is_some()
        },
        "SSH reconnect after child kill",
    );

    // Ensure no duplicate terminal events or automatic request replay occurred.
    thread::sleep(Duration::from_millis(50));
    for ev in initiator.next_events_filtered(10, 16, false) {
        assert_ne!(ev.get_i64("stream_id"), Some(stream_id));
        assert_ne!(ev.get_i64("req_id"), Some(77));
    }
    for ev in responder.next_events_filtered(10, 16, true) {
        assert_ne!(ev.get_str("kind"), Some("request"));
    }

    // Fresh RPC succeeds over the reconnected SSH link!
    let (rpc_tx, rpc_rx) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::CallSync {
        route: "svc.rpc".to_owned(),
        payload: Value::Str("after-ssh-reconnect".to_owned()),
        tx: rpc_tx,
    }));
    let reqs = responder.next_events_filtered(2000, 8, true);
    let in_id = reqs
        .iter()
        .find(|v| v.get_str("kind") == Some("request"))
        .and_then(|v| v.get_i64("in_id"))
        .unwrap();
    let (rep_tx, rep_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::Reply {
        in_id,
        payload: Value::Str("reconnected-ok".to_owned()),
        tx: rep_tx,
    }));
    rep_rx.recv().unwrap().unwrap();
    assert_eq!(
        rpc_rx.recv_timeout(Duration::from_secs(3)).unwrap(),
        Ok(Value::Str("reconnected-ok".to_owned()))
    );

    stop_bridge.store(true, Ordering::SeqCst);
    initiator.stop();
    responder.stop();
    drop(bridge_join.join());
    reset_handles();
}

#[test]
fn stop_and_stop_all_nodes_reap_children_before_returning() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();

    let dir = make_0700_dir("fmesh-lc-stop-");
    let sock = dir.path().join("stop.sock").to_string_lossy().into_owned();
    let pid_file = dir.path().join("child.pid");
    let pid_file_cmd = pid_file.clone();

    let node = spawn_node_instance_with_ssh_lifecycle_test_config(
        1,
        ResolvedEndpoint::Unix(sock),
        Vec::new(),
        false,
        TestSupervisorConfig {
            launcher: Some(make_launcher(move |_| {
                let script = format!("echo $$ > '{}'; exec sleep 30", pid_file_cmd.display());
                sh_cmd(&script)
            })),
            cancel_grace: Duration::from_millis(25),
        },
        SshLifecycleConfig::default(),
    )
    .unwrap();

    assert_eq!(
        node.add_link_ssh(2, sample_profile("stop-reap.example")),
        Ok(true)
    );
    wait_until(
        Duration::from_secs(3),
        || std::fs::read_to_string(&pid_file).is_ok_and(|s| !s.trim().is_empty()),
        "child pid written",
    );
    let pid: i32 = std::fs::read_to_string(&pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();

    node.stop();
    // Must ALREADY be reaped the instant `stop()` returns (zero race)!
    assert!(
        is_pid_reaped_immediately(pid),
        "child pid {pid} must be reaped before NodeHandle::stop returns"
    );

    // Also verify worker exit without Stop (via CommandSender drop) cleans up ingress + reaps child.
    let sock2 = dir
        .path()
        .join("err-exit.sock")
        .to_string_lossy()
        .into_owned();
    let ingress_sock = dir.path().join("err-ingress.sock");
    let pid_file2 = dir.path().join("child2.pid");
    let pid_file2_cmd = pid_file2.clone();
    let (cmd_sender, mut cmd_rx) = wake_channel::<NodeCmd>().unwrap();
    let (ready_tx, ready_rx) = mpsc::channel::<()>();

    let worker = thread::spawn(move || {
        let mut state = NodeState::new_for_test(1, &ResolvedEndpoint::Unix(sock2)).unwrap();
        state.ssh_supervisor = crate::mesh::ssh::LazySshSupervisor::with_test_config(
            None,
            TestSupervisorConfig {
                launcher: Some(make_launcher(move |_| {
                    let script = format!("echo $$ > '{}'; exec sleep 30", pid_file2_cmd.display());
                    sh_cmd(&script)
                })),
                cancel_grace: Duration::from_millis(25),
            },
        );
        let fd = cmd_rx.read_fd().unwrap();
        state.reactor.add_read(fd, 0).unwrap();
        ready_tx.send(()).ok();
        state.run_for_test(&mut cmd_rx);
    });
    ready_rx.recv_timeout(Duration::from_secs(3)).unwrap();

    let (itx, irx) = mpsc::channel();
    assert!(
        cmd_sender
            .send(NodeCmd::AcceptLinkSsh {
                peer_id: 8,
                socket_path: ingress_sock.clone(),
                tx: itx,
            })
            .is_accepted()
    );
    assert_eq!(irx.recv_timeout(Duration::from_secs(3)).unwrap(), Ok(true));
    assert!(ingress_sock.exists());

    let (dtx, drx) = mpsc::channel();
    assert!(
        cmd_sender
            .send(NodeCmd::AddLinkSsh {
                peer_id: 9,
                profile: sample_profile("worker-exit.example"),
                tx: dtx,
            })
            .is_accepted()
    );
    assert_eq!(drx.recv_timeout(Duration::from_secs(3)).unwrap(), Ok(true));
    wait_until(
        Duration::from_secs(3),
        || std::fs::read_to_string(&pid_file2).is_ok_and(|s| !s.trim().is_empty()),
        "child2 pid written",
    );
    let pid2: i32 = std::fs::read_to_string(&pid_file2)
        .unwrap()
        .trim()
        .parse()
        .unwrap();

    cmd_sender.begin_shutdown(None);
    drop(cmd_sender);
    worker.join().unwrap();
    assert_process_reaped(pid2, Duration::from_secs(1));
    assert!(!ingress_sock.exists());

    // Ensure stop_all_nodes is safe and complete.
    reset_handles();
}

#[test]
fn drop_while_connecting_cancels_child_and_disarms_lifecycle_timer() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();

    let dir = make_0700_dir("fmesh-lc-dropconn-");
    let sock = dir.path().join("drop.sock").to_string_lossy().into_owned();
    let pid_file = dir.path().join("child.pid");
    let pid_file_cmd = pid_file.clone();

    let node = spawn_node_instance_with_ssh_lifecycle_test_config(
        1,
        ResolvedEndpoint::Unix(sock),
        Vec::new(),
        false,
        TestSupervisorConfig {
            launcher: Some(make_launcher(move |_| {
                let script = format!("echo $$ > '{}'; exec sleep 30", pid_file_cmd.display());
                sh_cmd(&script)
            })),
            cancel_grace: Duration::from_millis(25),
        },
        SshLifecycleConfig::default(),
    )
    .unwrap();

    assert_eq!(
        node.add_link_ssh(2, sample_profile("drop-connecting.example")),
        Ok(true)
    );
    wait_until(
        Duration::from_secs(3),
        || std::fs::read_to_string(&pid_file).is_ok_and(|s| !s.trim().is_empty()),
        "child pid written",
    );
    let pid: i32 = std::fs::read_to_string(&pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();

    let (dtx, drx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::DropLink {
        peer_id: 2,
        tx: dtx,
    }));
    assert!(drx.recv_timeout(Duration::from_secs(2)).unwrap());
    assert_process_reaped(pid, Duration::from_secs(3));

    node.stop();
    reset_handles();
}

#[test]
fn live_stalled_handshake_deadline_cancels_child_and_retries_with_backoff() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();

    let dir = make_0700_dir("fmesh-lc-hs-");
    let sock = dir.path().join("hs.sock").to_string_lossy().into_owned();
    let launch_count = Arc::new(AtomicUsize::new(0));
    let launch_count_cb = Arc::clone(&launch_count);

    let mut lc_cfg = SshLifecycleConfig::default();
    lc_cfg.dial_deadline_override = Some(Duration::from_millis(60));
    lc_cfg.retry_base = Duration::from_millis(80);
    lc_cfg.retry_max = Duration::from_millis(320);
    lc_cfg.jitter_pct = 0;

    let node = spawn_node_instance_with_ssh_lifecycle_test_config(
        1,
        ResolvedEndpoint::Unix(sock),
        Vec::new(),
        false,
        TestSupervisorConfig {
            launcher: Some(make_launcher(move |_| {
                launch_count_cb.fetch_add(1, Ordering::SeqCst);
                // Child stays alive silently without sending FCH1 Hello reply.
                sh_cmd("exec sleep 30")
            })),
            cancel_grace: Duration::from_millis(20),
        },
        lc_cfg,
    )
    .unwrap();

    assert_eq!(
        node.add_link_ssh(2, sample_profile("stalled-hs.example")),
        Ok(true)
    );

    // Wait for first launch, handshake deadline (60ms) + backoff (80ms) -> second launch!
    wait_until(
        Duration::from_secs(3),
        || launch_count.load(Ordering::SeqCst) >= 2,
        "stalled handshake timed out and launched bounded retry",
    );
    assert!(find_route_entry(&query_routes(&node), "any.route").is_none());

    node.stop();
    reset_handles();
}
