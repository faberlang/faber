use super::client::{ChildLauncher, TestSupervisorConfig};
use super::{
    LazySshSupervisor, SshClientFailure, SshDialProfile, SshLaunchPlan, SshLinkRole,
    SshSupervisorEvent, SshWakeCallback,
};
use crate::TEST_LOCK;
use crate::channel::transport::ResolvedEndpoint;
use crate::mesh::names::auth::NameTrustConfig;
use crate::mesh::node::{
    NodeState, PeerAdmission, spawn_node_instance, spawn_node_instance_with_options,
    spawn_node_instance_with_ssh_test_config,
};
use crate::mesh::types::{NodeCmd, NodeConnRole, NodeHandle};
use crate::reactor_wake::wake_channel;
use faber_channel_wire::protocol::{
    FrameDecoder, FrameKind, MAGIC, RawFrame, Value, decode_value, encode_raw_frame,
    encode_value_vec,
};
use faber_channel_wire::reactor::Event;
use ring::signature::{self, KeyPair};
use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

fn make_0700_dir(prefix: &str) -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in("/tmp")
        .unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

fn sample_profile(host: &str) -> SshDialProfile {
    SshDialProfile::new(
        &format!("ssh://{host}:2222"),
        "mesh_dial_test",
        "/var/empty/mesh-dial-test-id",
        "/var/empty/mesh-dial-test-known-hosts",
    )
    .expect("valid test SshDialProfile")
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

fn make_test_node_state(my_id: u16, admission: PeerAdmission) -> (tempfile::TempDir, NodeState) {
    let dir = make_0700_dir("fmesh-dial-");
    let primary_sock = dir
        .path()
        .join(format!("primary-{my_id}.sock"))
        .to_string_lossy()
        .into_owned();
    let mut state = NodeState::new_for_test(my_id, &ResolvedEndpoint::Unix(primary_sock)).unwrap();
    state.peer_admission = admission;
    (dir, state)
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

fn query_routes(node: &NodeHandle) -> Value {
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Routes { tx }));
    rx.recv_timeout(Duration::from_secs(3)).unwrap()
}

fn query_endpoints(node: &NodeHandle) -> Value {
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Endpoints { tx }));
    rx.recv_timeout(Duration::from_secs(3)).unwrap()
}

fn query_stats(node: &NodeHandle) -> Value {
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Stats { tx }));
    rx.recv_timeout(Duration::from_secs(3)).unwrap()
}

fn find_route_entry<'a>(routes_val: &'a Value, route: &str) -> Option<&'a Value> {
    routes_val
        .get("routes")?
        .as_list()?
        .iter()
        .find(|entry| entry.get_str("route") == Some(route))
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

fn read_nonblocking_frame(stream: &mut UnixStream, timeout: Duration) -> RawFrame {
    let deadline = Instant::now() + timeout;
    let mut decoder = FrameDecoder::default();
    let mut buf = [0u8; 4096];
    while Instant::now() < deadline {
        if let Some(frame) = decoder.next_frame().unwrap() {
            return frame;
        }
        match stream.read(&mut buf) {
            Ok(0) => panic!("unexpected EOF reading frame from UnixStream"),
            Ok(n) => decoder.push(&buf[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => panic!("read error: {err}"),
        }
    }
    panic!("timed out reading frame from UnixStream");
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

fn pump_node_state_until<F: FnMut(&NodeState) -> bool>(
    state: &mut NodeState,
    timeout: Duration,
    mut cond: F,
) {
    let deadline = Instant::now() + timeout;
    let mut events = Vec::with_capacity(64);
    while Instant::now() < deadline {
        state.drain_ssh_events();
        state.drain_pending_drops();
        if cond(state) {
            return;
        }
        state.fire_expired_timers(Instant::now());
        if cond(state) {
            return;
        }
        state.reactor.wait(&mut events, Some(10)).unwrap();
        for ev in &events {
            state.dispatch_event_for_test(ev);
        }
        state.drain_buffered_reads();
        state.drain_pending_drops();
        state.flush_ls_updates(false);
    }
    panic!("NodeState did not satisfy condition before deadline");
}

struct FifoBridgeGuard {
    stop: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for FifoBridgeGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.join.take() {
            drop(handle.join());
        }
    }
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

struct BridgeObservation {
    first_magic: [u8; 4],
    hello_count_from_initiator: usize,
    hello_node_id: Option<i64>,
    hello_lsa_endpoints: Option<i64>,
    hello_lsa_names: Option<i64>,
}

fn spawn_fifo_ssh_bridge(
    to_bridge_fifo: PathBuf,
    from_bridge_fifo: PathBuf,
    ingress_sock_path: PathBuf,
    hold_hello_reply: Arc<AtomicBool>,
    obs: Arc<Mutex<Option<BridgeObservation>>>,
) -> FifoBridgeGuard {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);

    let join = thread::spawn(move || {
        // Open in exact matching order with the child shell (`cat > to_bridge` then `cat from_bridge`).
        let mut child_out = std::fs::OpenOptions::new()
            .read(true)
            .open(&to_bridge_fifo)
            .expect("open to_bridge fifo");
        let mut child_in = std::fs::OpenOptions::new()
            .write(true)
            .open(&from_bridge_fifo)
            .expect("open from_bridge fifo");

        set_fd_nonblocking(child_out.as_raw_fd());

        // 1. Capture the very first bytes written by the initiator on the supervised stream.
        let mut first_buf = Vec::new();
        let mut decoder = FrameDecoder::default();
        let mut tmp = [0u8; 4096];
        let mut first_hello: Option<RawFrame> = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while first_hello.is_none() && !stop_flag.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for initiator FCH1 Hello"
            );
            match child_out.read(&mut tmp) {
                Ok(0) => return,
                Ok(n) => {
                    first_buf.extend_from_slice(&tmp[..n]);
                    decoder.push(&tmp[..n]);
                    first_hello = decoder.next_frame().unwrap();
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                    ) =>
                {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => return,
            }
        }
        let Some(hello_frame) = first_hello else {
            return;
        };
        assert_eq!(hello_frame.kind, FrameKind::Hello);
        let hello_val = decode_value(&hello_frame.payload).unwrap();
        let mut first_magic = [0u8; 4];
        first_magic.copy_from_slice(&first_buf[..4]);

        {
            let mut guard = obs.lock().unwrap();
            *guard = Some(BridgeObservation {
                first_magic,
                hello_count_from_initiator: 1,
                hello_node_id: hello_val.get_i64("node_id"),
                hello_lsa_endpoints: hello_val.get_i64("lsa_endpoints"),
                hello_lsa_names: hello_val.get_i64("lsa_names"),
            });
        }

        // Allow test to inspect pre-Hello-reply state while child process is running.
        while hold_hello_reply.load(Ordering::Acquire) && !stop_flag.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(5));
        }
        if stop_flag.load(Ordering::Acquire) {
            return;
        }

        // Connect to peer's SSH ingress Unix socket and forward the captured initial bytes.
        let mut ingress = UnixStream::connect(&ingress_sock_path).expect("connect ssh ingress");
        set_fd_nonblocking(ingress.as_raw_fd());
        write_all_nonblocking(&mut ingress, &first_buf, Duration::from_secs(3));

        // Track any extra Hello frames emitted by initiator (must remain 1).
        let mut extra_decoder = FrameDecoder::default();
        let mut buf = [0u8; 16384];
        while !stop_flag.load(Ordering::Acquire) {
            let mut did_work = false;
            match child_out.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    did_work = true;
                    extra_decoder.push(&buf[..n]);
                    while let Some(frame) = extra_decoder.next_frame().unwrap() {
                        if frame.kind == FrameKind::Hello {
                            let mut guard = obs.lock().unwrap();
                            if let Some(ref mut o) = *guard {
                                o.hello_count_from_initiator += 1;
                            }
                        }
                    }
                    write_all_nonblocking(&mut ingress, &buf[..n], Duration::from_secs(3));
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
                    did_work = true;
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
            if !did_work {
                thread::sleep(Duration::from_millis(2));
            }
        }
    });

    FifoBridgeGuard {
        stop,
        join: Some(join),
    }
}

fn make_fifo_bridge_launcher(
    to_bridge: PathBuf,
    from_bridge: PathBuf,
    launch_count: Arc<AtomicUsize>,
) -> Arc<dyn ChildLauncher> {
    make_launcher(move |_| {
        launch_count.fetch_add(1, Ordering::SeqCst);
        let script = format!(
            "exec 3<&0\ncat <&3 > '{}' & p1=$!\ncat '{}' & p2=$!\ntrap 'kill \"$p1\" \"$p2\" 2>/dev/null; wait; exit 0' TERM INT\nwait \"$p2\"\nkill \"$p1\" 2>/dev/null\nwait \"$p1\" 2>/dev/null\n",
            to_bridge.display(),
            from_bridge.display(),
        );
        sh_cmd(&script)
    })
}

fn run_live_ssh_dial_e2e_case(initiator_id: u16, responder_id: u16) {
    let dir = make_0700_dir("fmesh-e2e-");
    let init_sock = dir
        .path()
        .join(format!("init-{initiator_id}.sock"))
        .to_string_lossy()
        .into_owned();
    let resp_sock = dir
        .path()
        .join(format!("resp-{responder_id}.sock"))
        .to_string_lossy()
        .into_owned();
    let ingress_sock = dir.path().join(format!("ssh-ingress-{initiator_id}.sock"));
    let to_bridge = dir.path().join("to_bridge.fifo");
    let from_bridge = dir.path().join("from_bridge.fifo");
    mkfifo(&to_bridge);
    mkfifo(&from_bridge);

    let launch_count = Arc::new(AtomicUsize::new(0));
    let launcher = make_fifo_bridge_launcher(
        to_bridge.clone(),
        from_bridge.clone(),
        Arc::clone(&launch_count),
    );

    let initiator = spawn_node_instance_with_ssh_test_config(
        initiator_id,
        ResolvedEndpoint::Unix(init_sock),
        vec![format!("init.svc.{initiator_id}")],
        false,
        TestSupervisorConfig {
            launcher: Some(launcher),
            cancel_grace: Duration::from_millis(80),
        },
    )
    .unwrap();

    let responder = spawn_node_instance(
        responder_id,
        ResolvedEndpoint::Unix(resp_sock),
        vec![format!("resp.svc.{responder_id}")],
        None,
        None,
    )
    .unwrap();

    // Configure responder endpoints and signed names to verify full capability parity over SSH.
    let (ep_tx, ep_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::SetEndpoints {
        endpoints: vec![format!("tcp://peer-{responder_id}.example:9100")],
        tx: ep_tx,
    }));
    ep_rx.recv().unwrap();

    let init_seed = [66u8; 32];
    let resp_seed = [77u8; 32];
    let init_pub: [u8; 32] = signature::Ed25519KeyPair::from_seed_unchecked(&init_seed)
        .unwrap()
        .public_key()
        .as_ref()
        .try_into()
        .unwrap();
    let resp_pub: [u8; 32] = signature::Ed25519KeyPair::from_seed_unchecked(&resp_seed)
        .unwrap()
        .public_key()
        .as_ref()
        .try_into()
        .unwrap();
    let mut pins = BTreeMap::new();
    pins.insert(initiator_id, init_pub);
    pins.insert(responder_id, resp_pub);
    let directory_key = [88u8; 32];

    let (cfg_tx, cfg_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::ConfigureNames {
        config: NameTrustConfig {
            scope_id: "ssh-dial-test".to_owned(),
            epoch: 1,
            local_origin: responder_id,
            signing_seed: resp_seed,
            directory_key,
            pins: pins.clone(),
        },
        tx: cfg_tx,
    }));
    cfg_rx.recv().unwrap().unwrap();
    let (cfg_tx2, cfg_rx2) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::ConfigureNames {
        config: NameTrustConfig {
            scope_id: "ssh-dial-test".to_owned(),
            epoch: 1,
            local_origin: initiator_id,
            signing_seed: init_seed,
            directory_key,
            pins,
        },
        tx: cfg_tx2,
    }));
    cfg_rx2.recv().unwrap().unwrap();
    let (sn_tx, sn_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::SetNames {
        primary: format!("node-{responder_id}"),
        aliases: vec![format!("alias-{responder_id}")],
        tx: sn_tx,
    }));
    sn_rx.recv().unwrap().unwrap();

    assert_eq!(
        responder.accept_link_ssh(initiator_id, ingress_sock.clone()),
        Ok(true)
    );

    let hold_hello_reply = Arc::new(AtomicBool::new(true));
    let obs = Arc::new(Mutex::new(None));
    let _bridge = spawn_fifo_ssh_bridge(
        to_bridge,
        from_bridge,
        ingress_sock,
        Arc::clone(&hold_hello_reply),
        Arc::clone(&obs),
    );

    // Initiate outbound SSH link regardless of node-ID ordering.
    assert_eq!(
        initiator.add_link_ssh(responder_id, sample_profile("peer.example")),
        Ok(true)
    );
    // Duplicate setup with identical profile must be idempotent and never launch a duplicate attempt.
    assert_eq!(
        initiator.add_link_ssh(responder_id, sample_profile("peer.example")),
        Ok(false)
    );
    assert_eq!(launch_count.load(Ordering::SeqCst), 1);

    // Wait until initiator has written its FCH1 Hello to the supervised stream.
    wait_until(
        Duration::from_secs(3),
        || obs.lock().unwrap().is_some(),
        "initiator FCH1 Hello on supervised stream",
    );
    {
        let guard = obs.lock().unwrap();
        let o = guard.as_ref().unwrap();
        assert_eq!(&o.first_magic, &MAGIC);
        assert_eq!(o.hello_node_id, Some(i64::from(initiator_id)));
        assert_eq!(o.hello_lsa_endpoints, Some(1));
        assert_eq!(o.hello_lsa_names, Some(1));
    }

    // While Hello reply has NOT arrived yet (process running alone!), no remote route may appear.
    thread::sleep(Duration::from_millis(40));
    let pre_routes = query_routes(&initiator);
    assert!(
        find_route_entry(&pre_routes, &format!("resp.svc.{responder_id}")).is_none(),
        "spawned process alone must NOT make route visible before Hello reply"
    );

    // Release Hello reply and let link establish.
    hold_hello_reply.store(false, Ordering::SeqCst);

    let target_route = format!("resp.svc.{responder_id}");
    wait_until(
        Duration::from_secs(5),
        || find_route_entry(&query_routes(&initiator), &target_route).is_some(),
        "remote route learned over SSH link",
    );
    wait_until(
        Duration::from_secs(5),
        || {
            find_route_entry(
                &query_routes(&responder),
                &format!("init.svc.{initiator_id}"),
            )
            .is_some()
        },
        "initiator route learned on responder over SSH link",
    );

    // Verify endpoints and signed names propagated over the exact same SSH link.
    wait_until(
        Duration::from_secs(3),
        || {
            let eps = query_endpoints(&initiator);
            eps.as_list().is_some_and(|list| {
                list.iter().any(|item| {
                    item.get_i64("node_id") == Some(i64::from(responder_id))
                        && item.get_str("endpoint")
                            == Some(format!("tcp://peer-{responder_id}.example:9100").as_str())
                })
            })
        },
        "lsa_endpoints propagated over SSH link",
    );
    wait_until(
        Duration::from_secs(3),
        || {
            let (tx, rx) = mpsc::channel();
            assert!(initiator.send_cmd(NodeCmd::ResolveName {
                name: format!("node-{responder_id}"),
                tx,
            }));
            matches!(rx.recv().unwrap(), Ok(resolved) if resolved.node_id == responder_id)
        },
        "lsa_names resolved over SSH link",
    );

    // Bidirectional RPC over the supervised SSH stream (initiator -> responder).
    let (rpc_tx, rpc_rx) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::CallSync {
        route: target_route.clone(),
        payload: Value::Str("ping-over-ssh".to_owned()),
        tx: rpc_tx,
    }));
    let req_events = responder.next_events_filtered(2000, 16, true);
    let req = req_events
        .iter()
        .find(|v| v.get_str("kind") == Some("request"))
        .expect("responder received request");
    let in_id = req.get_i64("in_id").unwrap();
    assert_eq!(
        req.get("payload").and_then(Value::as_str),
        Some("ping-over-ssh")
    );
    let (rep_tx, rep_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::Reply {
        in_id,
        payload: Value::Str("pong-over-ssh".to_owned()),
        tx: rep_tx,
    }));
    rep_rx.recv().unwrap().unwrap();
    assert_eq!(
        rpc_rx.recv_timeout(Duration::from_secs(3)).unwrap(),
        Ok(Value::Str("pong-over-ssh".to_owned()))
    );

    // Reverse RPC (responder -> initiator) over that EXACT SAME SSH stream.
    let (rev_tx, rev_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::CallSync {
        route: format!("init.svc.{initiator_id}"),
        payload: Value::Str("reverse-ping".to_owned()),
        tx: rev_tx,
    }));
    let init_events = initiator.next_events_filtered(2000, 16, true);
    let init_req = init_events
        .iter()
        .find(|v| v.get_str("kind") == Some("request"))
        .expect("initiator received reverse request");
    let init_in_id = init_req.get_i64("in_id").unwrap();
    let (rep_tx2, rep_rx2) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::Reply {
        in_id: init_in_id,
        payload: Value::Str("reverse-pong".to_owned()),
        tx: rep_tx2,
    }));
    rep_rx2.recv().unwrap().unwrap();
    assert_eq!(
        rev_rx.recv_timeout(Duration::from_secs(3)).unwrap(),
        Ok(Value::Str("reverse-pong".to_owned()))
    );

    // Verify no duplicate handshake occurred and gossip crossed the SSH stream.
    assert_eq!(
        obs.lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .hello_count_from_initiator,
        1
    );
    let init_stats = query_stats(&initiator);
    assert!(init_stats.get_i64("gossip_tx").unwrap_or(0) > 0);
    assert!(init_stats.get_i64("gossip_rx").unwrap_or(0) > 0);

    // Bidirectional stream (Open / Send / FinishSend / PushItem / Finish) over the same SSH stream.
    let (open_tx, open_rx) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::Open {
        route: target_route.clone(),
        payload: Value::Str("stream-open".to_owned()),
        tx: open_tx,
    }));
    let stream_id = open_rx
        .recv_timeout(Duration::from_secs(3))
        .unwrap()
        .unwrap();
    let s_reqs = responder.next_events_filtered(2000, 16, true);
    let s_req = s_reqs
        .iter()
        .find(|v| v.get_str("kind") == Some("request"))
        .expect("responder received stream open");
    let s_in_id = s_req.get_i64("in_id").unwrap();
    let (send_tx, send_rx) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::Send {
        stream_id,
        payload: Value::Str("stream-chunk".to_owned()),
        tx: send_tx,
    }));
    send_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .unwrap();
    let (fin_tx, fin_rx) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::FinishSend {
        stream_id,
        tx: fin_tx,
    }));
    fin_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .unwrap();
    let s_chunks = responder.next_events_filtered(2000, 16, true);
    assert!(
        s_chunks
            .iter()
            .any(|v| v.get_str("kind") == Some("inbound_send")
                && v.get_i64("in_id") == Some(s_in_id)
                && v.get("payload").and_then(Value::as_str) == Some("stream-chunk"))
    );
    let (push_tx, push_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::PushItem {
        in_id: s_in_id,
        payload: Value::Str("stream-item".to_owned()),
        tx: push_tx,
    }));
    assert!(
        push_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .unwrap()
    );
    let (rfin_tx, rfin_rx) = mpsc::channel();
    assert!(responder.send_cmd(NodeCmd::Finish {
        in_id: s_in_id,
        tx: rfin_tx,
    }));
    rfin_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .unwrap();
    let mut got_item = false;
    let mut got_done = false;
    let s_deadline = Instant::now() + Duration::from_secs(3);
    while (!got_item || !got_done) && Instant::now() < s_deadline {
        for ev in initiator.next_events_filtered(200, 16, false) {
            if ev.get_str("kind") == Some("item")
                && ev.get_i64("stream_id") == Some(stream_id)
                && ev.get("data").and_then(Value::as_str) == Some("stream-item")
            {
                got_item = true;
            }
            if ev.get_str("kind") == Some("done") && ev.get_i64("stream_id") == Some(stream_id) {
                got_done = true;
            }
        }
    }
    assert!(
        got_item && got_done,
        "stream item and done must arrive over SSH"
    );

    // Explicit DropLink removes the route and cleans up.
    let (drop_tx, drop_rx) = mpsc::channel();
    assert!(initiator.send_cmd(NodeCmd::DropLink {
        peer_id: responder_id,
        tx: drop_tx,
    }));
    assert!(drop_rx.recv_timeout(Duration::from_secs(3)).unwrap());
    wait_until(
        Duration::from_secs(3),
        || find_route_entry(&query_routes(&initiator), &target_route).is_none(),
        "route withdrawn after DropLink",
    );

    initiator.stop();
    responder.stop();
}

#[test]
fn non_ssh_node_never_spawns_supervisor_thread() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(1, PeerAdmission::DesiredOnly);
    assert!(!state.ssh_supervisor.is_running());

    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddRoute {
        route: "plain.svc".to_owned(),
        tx,
    });
    assert!(rx.recv().unwrap());
    state.drain_ssh_events();
    assert!(!state.ssh_supervisor.is_running());
}

#[test]
fn live_ssh_dial_activates_link_for_low_to_high_boundary_ids() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    run_live_ssh_dial_e2e_case(0, 65535);
}

#[test]
fn live_ssh_dial_activates_link_for_high_to_low_boundary_ids() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    run_live_ssh_dial_e2e_case(65535, 0);
}

#[test]
fn partial_hello_fragments_succeed_only_once_complete() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(10, PeerAdmission::DesiredOnly);
    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|_| sh_cmd("exec sleep 30"))),
        cancel_grace: Duration::from_millis(20),
    };
    state.ssh_supervisor = LazySshSupervisor::with_test_config(None, cfg);

    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 2,
        profile: sample_profile("frag.example"),
        tx,
    });
    assert_eq!(rx.recv().unwrap(), Ok(true));

    // Wait for Started event to be processed into an un-handshaked NodeConn.
    pump_node_state_until(&mut state, Duration::from_secs(3), |s| s.conns.len() == 1);
    let cid = *state.conns.keys().next().unwrap();
    assert!(!state.peer_to_conn.contains_key(&2));

    // Swap out the child stream? Actually, we can feed fragmented Hello through `install_outbound_mesh_stream` directly
    // or inject a controlled UnixStream pair via Started. Let's test fragmented byte-by-byte Hello via controlled Started!
    state.drop_conn(cid);
    assert!(state.conns.is_empty());

    let (tx2, rx2) = mpsc::channel();
    state.handle_cmd(NodeCmd::DropLink {
        peer_id: 2,
        tx: tx2,
    });
    assert!(rx2.recv().unwrap());

    // Configure Dial policy and inject a controlled UnixStream pair as Started.
    state
        .configure_ssh_dial(2, sample_profile("frag2.example"))
        .unwrap();
    let (generation, attempt_id) = state.ssh_policies.allocate_attempt(2).unwrap();
    let (node_stream, mut peer_stream) = UnixStream::pair().unwrap();
    node_stream.set_nonblocking(true).unwrap();

    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 2,
        generation,
        attempt_id,
        stream: node_stream,
    });
    assert_eq!(state.conns.len(), 1);
    let dial_cid = *state.conns.keys().next().unwrap();

    // First frame written by node 10 must be its FCH1 Hello.
    peer_stream.set_nonblocking(true).unwrap();
    let init_hello = read_nonblocking_frame(&mut peer_stream, Duration::from_secs(2));
    assert_eq!(init_hello.kind, FrameKind::Hello);
    assert!(!state.peer_to_conn.contains_key(&2));

    // Deliver peer Hello byte-by-byte across separate reactor reads.
    let reply_bytes = encode_hello_bytes(2, false, false);
    assert!(reply_bytes.len() > 10);
    for (idx, byte) in reply_bytes.iter().enumerate() {
        peer_stream.write_all(&[*byte]).unwrap();
        peer_stream.flush().unwrap();
        state.dispatch_event_for_test(&Event::readable(dial_cid, false));
        if idx + 1 < reply_bytes.len() {
            assert!(
                !state.peer_to_conn.contains_key(&2),
                "link must not come up after partial byte {}/{}",
                idx + 1,
                reply_bytes.len()
            );
        }
    }
    assert_eq!(state.peer_to_conn.get(&2), Some(&dial_cid));
    assert!(matches!(
        state.conns.get(&dial_cid).map(|c| &c.role),
        Some(NodeConnRole::Mesh {
            peer_id: 2,
            handshake_done: true
        })
    ));
    assert_eq!(
        state
            .conns
            .get(&dial_cid)
            .map(|c| (c.lsa_endpoints, c.lsa_names)),
        Some((false, false))
    );
}

#[test]
fn wrong_hello_failed_spawn_and_stale_events_keep_ssh_pin_and_reject_routes() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(20, PeerAdmission::DesiredOnly);

    // 1. Wrong Hello (wrong node_id) drops connection and preserves SSH pin.
    state
        .configure_ssh_dial(5, sample_profile("wrong-id.example"))
        .unwrap();
    let (gen1, att1) = state.ssh_policies.allocate_attempt(5).unwrap();
    let (node_stream, mut peer_stream) = UnixStream::pair().unwrap();
    node_stream.set_nonblocking(true).unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 5,
        generation: gen1,
        attempt_id: att1,
        stream: node_stream,
    });
    let cid = *state.conns.keys().next().unwrap();
    let bad_hello = encode_hello_bytes(99, true, true);
    peer_stream.write_all(&bad_hello).unwrap();
    state.dispatch_event_for_test(&Event::readable(cid, false));
    assert!(!state.conns.contains_key(&cid));
    assert!(!state.peer_to_conn.contains_key(&5));
    assert!(state.ssh_policies.is_protected(5));
    assert_eq!(state.ssh_policies.get(5).unwrap().active_attempt_id, None);

    // 2. Wrong Hello (non-Hello frame kind) drops connection and preserves SSH pin.
    let (gen2, att2) = (gen1, state.ssh_policies.allocate_attempt(5).unwrap().1);
    let (node_stream2, mut peer_stream2) = UnixStream::pair().unwrap();
    node_stream2.set_nonblocking(true).unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 5,
        generation: gen2,
        attempt_id: att2,
        stream: node_stream2,
    });
    let cid2 = *state.conns.keys().next().unwrap();
    let ping_frame = RawFrame {
        kind: FrameKind::Ping,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 1,
        deadline_ms: 0,
        route: String::new(),
        payload: Vec::new(),
    };
    let mut ping_bytes = Vec::new();
    encode_raw_frame(&ping_frame, &mut ping_bytes).unwrap();
    peer_stream2.write_all(&ping_bytes).unwrap();
    state.dispatch_event_for_test(&Event::readable(cid2, false));
    assert!(!state.conns.contains_key(&cid2));
    assert!(!state.peer_to_conn.contains_key(&5));
    assert!(state.ssh_policies.is_protected(5));

    // 3. Failed spawn clears active_attempt_id and keeps SSH pin.
    let (_, att3) = state.ssh_policies.allocate_attempt(5).unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Failed {
        peer_id: 5,
        generation: gen2,
        attempt_id: att3,
        reason: SshClientFailure::SpawnFailed,
    });
    assert!(state.ssh_policies.is_protected(5));
    assert_eq!(state.ssh_policies.get(5).unwrap().active_attempt_id, None);

    // 4. Stale Started / Exited from superseded attempt or wrong generation are ignored without disturbing active link.
    let (_, att4) = state.ssh_policies.allocate_attempt(5).unwrap();
    let (live_node_stream, mut live_peer_stream) = UnixStream::pair().unwrap();
    live_node_stream.set_nonblocking(true).unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 5,
        generation: gen2,
        attempt_id: att4,
        stream: live_node_stream,
    });
    let live_cid = *state.conns.keys().next().unwrap();
    live_peer_stream
        .write_all(&encode_hello_bytes(5, true, true))
        .unwrap();
    state.dispatch_event_for_test(&Event::readable(live_cid, false));
    assert_eq!(state.peer_to_conn.get(&5), Some(&live_cid));

    // Inject stale Started (old attempt_id `att1` and old generation `gen1 + 999`): must drop stream and keep live link.
    let (stale_node_stream, mut stale_peer_stream) = UnixStream::pair().unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 5,
        generation: gen2,
        attempt_id: att1,
        stream: stale_node_stream,
    });
    let mut probe = [0u8; 8];
    assert_eq!(stale_peer_stream.read(&mut probe).unwrap(), 0);
    assert_eq!(state.peer_to_conn.get(&5), Some(&live_cid));

    // Inject stale Exited (old attempt_id `att1`): must not clear `att4` or disturb live link.
    state.handle_ssh_event_for_test(SshSupervisorEvent::Exited {
        peer_id: 5,
        generation: gen2,
        attempt_id: att1,
        code: Some(1),
        signal: None,
        reason: SshClientFailure::ProcessExited,
    });
    assert_eq!(
        state.ssh_policies.get(5).unwrap().active_attempt_id,
        Some(att4)
    );
    assert_eq!(state.peer_to_conn.get(&5), Some(&live_cid));
}

#[test]
fn late_started_after_drop_link_closes_stream_and_never_installs_route() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(30, PeerAdmission::DesiredOnly);
    let cfg = TestSupervisorConfig {
        launcher: Some(make_launcher(|_| sh_cmd("exec sleep 30"))),
        cancel_grace: Duration::from_millis(20),
    };
    state.ssh_supervisor = LazySshSupervisor::with_test_config(None, cfg);

    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 7,
        profile: sample_profile("late.example"),
        tx,
    });
    assert_eq!(rx.recv().unwrap(), Ok(true));
    let policy = state.ssh_policies.get(7).unwrap().clone();
    let att = policy.active_attempt_id.unwrap();
    let gen_id = policy.generation;

    // Immediately DropLink before consuming Started.
    let (dtx, drx) = mpsc::channel();
    state.handle_cmd(NodeCmd::DropLink {
        peer_id: 7,
        tx: dtx,
    });
    assert!(drx.recv().unwrap());
    assert!(!state.ssh_policies.is_protected(7));

    // Even if supervisor emitted Started before seeing CancelPeer, draining SSH events must close it cleanly.
    state.drain_ssh_events();
    assert!(state.conns.is_empty());
    assert!(!state.peer_to_conn.contains_key(&7));

    // And an explicit late Started / Exited event for that dropped generation must close FD immediately.
    let (late_stream, mut peer_end) = UnixStream::pair().unwrap();
    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 7,
        generation: gen_id,
        attempt_id: att,
        stream: late_stream,
    });
    let mut buf = [0u8; 8];
    assert_eq!(peer_end.read(&mut buf).unwrap(), 0);
    assert!(state.conns.is_empty());
    assert!(!state.peer_to_conn.contains_key(&7));

    state.handle_ssh_event_for_test(SshSupervisorEvent::Exited {
        peer_id: 7,
        generation: gen_id,
        attempt_id: att,
        code: Some(0),
        signal: None,
        reason: SshClientFailure::Cancelled,
    });
    assert!(state.conns.is_empty());
}

#[test]
fn stalled_ssh_peer_keeps_ordinary_links_and_local_commands_responsive() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = make_0700_dir("fmesh-stalled-");
    let sock_a = dir.path().join("a.sock").to_string_lossy().into_owned();
    let sock_b = dir.path().join("b.sock").to_string_lossy().into_owned();

    // Node 1 has an SSH link to peer 99 whose child hangs silently without ever sending Hello.
    let node_a = spawn_node_instance_with_ssh_test_config(
        1,
        ResolvedEndpoint::Unix(sock_a.clone()),
        vec!["a.local".to_owned()],
        true,
        TestSupervisorConfig {
            launcher: Some(make_launcher(|_| sh_cmd("exec sleep 30"))),
            cancel_grace: Duration::from_millis(30),
        },
    )
    .unwrap();
    let node_b = spawn_node_instance_with_options(
        2,
        ResolvedEndpoint::Unix(sock_b.clone()),
        vec!["b.remote".to_owned()],
        None,
        None,
        Vec::new(),
        true,
        None,
    )
    .unwrap();

    assert_eq!(
        node_a.add_link_ssh(99, sample_profile("stalled.example")),
        Ok(true)
    );

    // Connect ordinary link between Node 1 and Node 2 while peer 99 stays stalled.
    let (ltx, lrx) = mpsc::channel();
    assert!(node_a.send_cmd(NodeCmd::AddLink {
        peer_id: 2,
        target: ResolvedEndpoint::Unix(sock_b),
        tls: None,
        headers: Vec::new(),
        tx: ltx,
    }));
    assert_eq!(lrx.recv_timeout(Duration::from_secs(2)).unwrap(), Ok(true));

    wait_until(
        Duration::from_secs(3),
        || find_route_entry(&query_routes(&node_a), "b.remote").is_some(),
        "ordinary route learned despite stalled SSH peer",
    );

    // Stats and local RPC work immediately without blocking on stalled peer 99.
    let stats = query_stats(&node_a);
    assert!(stats.as_map().is_some());

    let (rpc_tx, rpc_rx) = mpsc::channel();
    assert!(node_a.send_cmd(NodeCmd::CallSync {
        route: "b.remote".to_owned(),
        payload: Value::Str("hello-plain".to_owned()),
        tx: rpc_tx,
    }));
    let reqs = node_b.next_events_filtered(2000, 8, true);
    let in_id = reqs
        .iter()
        .find(|v| v.get_str("kind") == Some("request"))
        .and_then(|v| v.get_i64("in_id"))
        .unwrap();
    let (rtx, rrx) = mpsc::channel();
    assert!(node_b.send_cmd(NodeCmd::Reply {
        in_id,
        payload: Value::Str("ok-plain".to_owned()),
        tx: rtx,
    }));
    rrx.recv().unwrap().unwrap();
    assert_eq!(
        rpc_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        Ok(Value::Str("ok-plain".to_owned()))
    );

    node_a.stop();
    node_b.stop();
}

#[test]
fn dropping_node_handle_without_stop_shuts_down_worker_and_reaps_child() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = make_0700_dir("fmesh-drop-");
    let sock = dir.path().join("drop.sock").to_string_lossy().into_owned();
    let pid_file = dir.path().join("child.pid");
    let pid_file_cmd = pid_file.clone();

    let node = spawn_node_instance_with_ssh_test_config(
        1,
        ResolvedEndpoint::Unix(sock),
        Vec::new(),
        false,
        TestSupervisorConfig {
            launcher: Some(make_launcher(move |_| {
                let script = format!("echo $$ > '{}'; exec sleep 30", pid_file_cmd.display());
                sh_cmd(&script)
            })),
            cancel_grace: Duration::from_millis(30),
        },
    )
    .unwrap();

    assert_eq!(
        node.add_link_ssh(2, sample_profile("drop-handle.example")),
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

    // Drop NodeHandle without explicitly calling `stop()`.
    drop(node);
    assert_process_reaped(pid, Duration::from_secs(3));
}

#[test]
fn dropping_command_sender_without_stop_exits_reactor_with_zero_reference_cycle() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = make_0700_dir("fmesh-nocycle-");
    let sock = dir
        .path()
        .join("nocycle.sock")
        .to_string_lossy()
        .into_owned();
    let pid_file = dir.path().join("child.pid");
    let pid_file_cmd = pid_file.clone();

    let (cmd_sender, mut cmd_rx) = wake_channel::<NodeCmd>().unwrap();
    let wake_notifier = cmd_sender.wake().clone();
    let ssh_wake: SshWakeCallback = Arc::new(move || {
        let _woke = wake_notifier.notify();
    });
    let (ready_tx, ready_rx) = mpsc::channel::<()>();

    let worker = thread::spawn(move || {
        let mut state = NodeState::new_for_test(1, &ResolvedEndpoint::Unix(sock)).unwrap();
        state.ssh_supervisor = LazySshSupervisor::with_test_config(
            Some(ssh_wake),
            TestSupervisorConfig {
                launcher: Some(make_launcher(move |_| {
                    let script = format!("echo $$ > '{}'; exec sleep 30", pid_file_cmd.display());
                    sh_cmd(&script)
                })),
                cancel_grace: Duration::from_millis(30),
            },
        );
        let wake_rx_fd = cmd_rx.read_fd().unwrap();
        state.reactor.add_read(wake_rx_fd, 0).unwrap();
        let _sent = ready_tx.send(());
        state.run_for_test(&mut cmd_rx);
    });
    ready_rx.recv_timeout(Duration::from_secs(3)).unwrap();

    let (tx, rx) = mpsc::channel();
    assert!(
        cmd_sender
            .send(NodeCmd::AddLinkSsh {
                peer_id: 4,
                profile: sample_profile("nocycle.example"),
                tx,
            })
            .is_accepted()
    );
    assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap(), Ok(true));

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

    // Begin shutdown WITHOUT sending `NodeCmd::Stop` and drop `cmd_sender`.
    // If `ssh_supervisor`'s wake callback held a reference cycle keeping `mpsc::Sender` alive,
    // `cmd_rx` would never observe `DrainOutcome::Closed` and `worker.join()` would hang.
    cmd_sender.begin_shutdown(None);
    drop(cmd_sender);

    let (done_tx, done_rx) = mpsc::channel();
    thread::spawn(move || {
        worker.join().unwrap();
        let _sent = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("worker thread must exit immediately when CommandSender is dropped");
    assert_process_reaped(pid, Duration::from_secs(3));
}

#[test]
fn add_link_ssh_rejects_self_peer_and_role_conflicts_without_disturbing_existing_policy() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (dir, mut state) = make_test_node_state(11, PeerAdmission::DesiredOnly);

    // Self-peer rejected.
    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 11,
        profile: sample_profile("self.example"),
        tx,
    });
    assert!(rx.recv().unwrap().is_err());
    assert!(!state.ssh_supervisor.is_running());

    // Ingress policy conflict rejected without touching ingress binding.
    let ingress_sock = dir.path().join("peer2.sock");
    let (tx2, rx2) = mpsc::channel();
    state.handle_cmd(NodeCmd::AcceptLinkSsh {
        peer_id: 2,
        socket_path: ingress_sock.clone(),
        tx: tx2,
    });
    assert_eq!(rx2.recv().unwrap(), Ok(true));

    let (tx3, rx3) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 2,
        profile: sample_profile("conflict.example"),
        tx: tx3,
    });
    assert!(rx3.recv().unwrap().is_err());
    assert!(state.ssh_ingress.has_peer(2));
    assert_eq!(
        state.ssh_policies.get(2).unwrap().role(),
        SshLinkRole::Ingress
    );
}

#[test]
fn live_spawn_failure_and_early_exit_clear_attempt_and_preserve_ssh_pin() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = make_0700_dir("fmesh-fail-");
    let sock_fail = dir.path().join("fail.sock").to_string_lossy().into_owned();

    // 1. Live SpawnFailed via WakeNotifier on a real node handle.
    let node_fail = spawn_node_instance_with_ssh_test_config(
        1,
        ResolvedEndpoint::Unix(sock_fail),
        Vec::new(),
        false,
        TestSupervisorConfig {
            launcher: Some(make_launcher(|_| {
                Command::new("/nonexistent/faber-ssh-missing-bin")
            })),
            cancel_grace: Duration::from_millis(20),
        },
    )
    .unwrap();
    assert_eq!(
        node_fail.add_link_ssh(2, sample_profile("missing.example")),
        Ok(true)
    );
    thread::sleep(Duration::from_millis(50));
    // Re-adding the same profile returns Ok(false) (SSH pin preserved, no plaintext fallback).
    assert_eq!(
        node_fail.add_link_ssh(2, sample_profile("missing.example")),
        Ok(false)
    );
    let (plain_tx, plain_rx) = mpsc::channel();
    assert!(node_fail.send_cmd(NodeCmd::AddLink {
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
    assert!(find_route_entry(&query_routes(&node_fail), "any.route").is_none());
    node_fail.stop();

    // 2. Live early exit before Hello clears attempt and cleans up un-handshaked NodeConn.
    let (_dir2, mut state) = make_test_node_state(12, PeerAdmission::DesiredOnly);
    state.ssh_supervisor = LazySshSupervisor::with_test_config(
        None,
        TestSupervisorConfig {
            launcher: Some(make_launcher(|_| sh_cmd("exit 255"))),
            cancel_grace: Duration::from_millis(20),
        },
    );
    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLinkSsh {
        peer_id: 3,
        profile: sample_profile("early-exit.example"),
        tx,
    });
    assert_eq!(rx.recv().unwrap(), Ok(true));
    pump_node_state_until(&mut state, Duration::from_secs(3), |s| {
        s.ssh_policies
            .get(3)
            .is_some_and(|p| p.active_attempt_id.is_none())
            && s.conns.is_empty()
    });
    assert!(state.ssh_policies.is_protected(3));
    assert!(!state.peer_to_conn.contains_key(&3));
}

#[test]
fn legacy_peer_capabilities_over_ssh_stream_project_lsa_without_endpoints_or_names() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_dir, mut state) = make_test_node_state(40, PeerAdmission::DesiredOnly);
    state.local_endpoints = vec!["tcp://local-40.example:9000".to_owned()];

    state
        .configure_ssh_dial(41, sample_profile("legacy-ssh.example"))
        .unwrap();
    let (generation, attempt_id) = state.ssh_policies.allocate_attempt(41).unwrap();
    let (node_stream, mut peer_stream) = UnixStream::pair().unwrap();
    node_stream.set_nonblocking(true).unwrap();
    peer_stream.set_nonblocking(true).unwrap();

    state.handle_ssh_event_for_test(SshSupervisorEvent::Started {
        peer_id: 41,
        generation,
        attempt_id,
        stream: node_stream,
    });
    let cid = *state.conns.keys().next().unwrap();

    let init_hello = read_nonblocking_frame(&mut peer_stream, Duration::from_secs(2));
    assert_eq!(init_hello.kind, FrameKind::Hello);

    // Peer 41 replies with a legacy Hello (lsa_endpoints=false, lsa_names=false).
    peer_stream
        .write_all(&encode_hello_bytes(41, false, false))
        .unwrap();
    state.dispatch_event_for_test(&Event::readable(cid, false));
    assert_eq!(state.peer_to_conn.get(&41), Some(&cid));
    assert_eq!(
        state
            .conns
            .get(&cid)
            .map(|c| (c.lsa_endpoints, c.lsa_names)),
        Some((false, false))
    );

    // Peer 41 receives DBD summary, then node 40 originates LSA projected as legacy.
    let dbd = read_nonblocking_frame(&mut peer_stream, Duration::from_secs(2));
    assert_eq!(dbd.kind, FrameKind::Dbd);
    state.originate_my_lsa(None);
    let lsa = read_nonblocking_frame(&mut peer_stream, Duration::from_secs(2));
    assert_eq!(lsa.kind, FrameKind::Lsa);
    let decoded = faber_channel_wire::routing::decode_extended_lsa(&lsa.payload).unwrap();
    assert_eq!(decoded.base.origin, 40);
    assert!(decoded.base.endpoints.is_empty());
    assert!(decoded.names_record.is_none());
}
