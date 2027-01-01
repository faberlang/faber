use super::{
    MAX_PENDING_SSH_INGRESS_PER_PEER, MAX_SSH_INGRESS_ACCEPTS_PER_TURN, SshIngressBinding,
    SshIngressError, SshIngressTable,
};
use crate::TEST_LOCK;
use crate::channel::transport::ResolvedEndpoint;
use crate::mesh::node::{NodeState, PeerAdmission, spawn_node_instance_with_options};
use crate::mesh::ssh::SshDialProfile;
use crate::mesh::types::{
    ConnProvenance, DesiredPeer, NodeCmd, NodeConnRole, SSH_INGRESS_TOKEN_BIT, is_ssh_ingress_token,
};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameDecoder, FrameKind, RawFrame, Value, decode_value, encode_raw_frame,
    encode_value_vec,
};
use faber_channel_wire::reactor::Event;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn make_0700_dir(prefix: &str) -> tempfile::TempDir {
    let dir = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in("/tmp")
        .unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

fn make_test_node_state(my_id: u16, admission: PeerAdmission) -> (tempfile::TempDir, NodeState) {
    let dir = make_0700_dir("fmesh-ing-");
    let primary_sock = dir
        .path()
        .join(format!("primary-{my_id}.sock"))
        .to_string_lossy()
        .into_owned();
    let mut state = NodeState::new_for_test(my_id, &ResolvedEndpoint::Unix(primary_sock)).unwrap();
    state.peer_admission = admission;
    (dir, state)
}

fn encode_hello_bytes(peer_id: u16) -> Vec<u8> {
    let payload = encode_value_vec(&Value::Map(vec![
        ("kind".to_owned(), Value::Str("mesh".to_owned())),
        ("lsa_endpoints".to_owned(), Value::Int(1)),
        ("lsa_names".to_owned(), Value::Int(1)),
        ("node_id".to_owned(), Value::Int(i64::from(peer_id))),
    ]));
    let frame = RawFrame {
        kind: FrameKind::Hello,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 0,
        deadline_ms: 0,
        route: String::new(),
        payload,
    };
    let mut out = Vec::new();
    encode_raw_frame(&frame, &mut out).unwrap();
    out
}

fn read_one_frame<R: Read>(stream: &mut R) -> std::io::Result<Option<RawFrame>> {
    let mut decoder = FrameDecoder::default();
    let mut buf = [0u8; 4096];
    loop {
        if let Some(frame) = decoder
            .next_frame()
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?
        {
            return Ok(Some(frame));
        }
        match stream.read(&mut buf) {
            Ok(0) => return Ok(None),
            Ok(n) => {
                decoder.push(&buf[..n]);
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

fn assert_stream_rejected<S: Read + Write>(mut stream: S, claimed_peer_id: u16, label: &str) {
    stream
        .write_all(&encode_hello_bytes(claimed_peer_id))
        .unwrap();
    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(0) => {}
        Ok(n) => panic!("{label}: expected immediate close, got {n} bytes"),
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::UnexpectedEof
            ) => {}
        Err(err) => panic!("{label}: unexpected read error: {err}"),
    }
}

fn connect_unix_hello(sock_path: &Path, claimed_peer_id: u16) -> UnixStream {
    let mut stream = UnixStream::connect(sock_path).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
        .write_all(&encode_hello_bytes(claimed_peer_id))
        .unwrap();
    let reply = read_one_frame(&mut stream)
        .unwrap()
        .expect("expected Hello reply on authorized ingress socket");
    assert_eq!(reply.kind, FrameKind::Hello);
    let val = decode_value(&reply.payload).unwrap();
    assert_eq!(val.get_str("kind"), Some("mesh"));
    assert_eq!(val.get_i64("node_id"), Some(0));
    stream
}

fn send_open_rpc<S: Read + Write>(stream: &mut S, conv_id: u32, route: &str, payload: &str) {
    let frame = RawFrame {
        kind: FrameKind::Open,
        flags: FLAG_END_STREAM,
        ttl: 8,
        hops: 1,
        conv_id,
        seq: 0,
        deadline_ms: 0,
        route: route.to_owned(),
        payload: encode_value_vec(&Value::Str(payload.to_owned())),
    };
    let mut wire = Vec::new();
    encode_raw_frame(&frame, &mut wire).unwrap();
    stream.write_all(&wire).unwrap();
}

fn wait_for_reply_item<S: Read>(stream: &mut S, expected_conv_id: u32) -> String {
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut decoder = FrameDecoder::default();
    let mut buf = [0u8; 4096];
    while Instant::now() < deadline {
        match stream.read(&mut buf) {
            Ok(0) => panic!("connection closed before reply arrived"),
            Ok(n) => {
                decoder.push(&buf[..n]);
                while let Some(frame) = decoder.next_frame().unwrap() {
                    if frame.kind == FrameKind::Item && frame.conv_id == expected_conv_id {
                        let val = decode_value(&frame.payload).unwrap();
                        return val.as_str().unwrap().to_owned();
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => panic!("read failed waiting for reply: {err}"),
        }
    }
    panic!("timed out waiting for Item reply on conv {expected_conv_id}");
}

fn cmd_accept_link_ssh(
    state: &mut NodeState,
    peer_id: u16,
    socket_path: &Path,
) -> Result<bool, String> {
    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AcceptLinkSsh {
        peer_id,
        socket_path: socket_path.to_path_buf(),
        tx,
    });
    rx.recv().unwrap()
}

fn cmd_drop_link(state: &mut NodeState, peer_id: u16) -> bool {
    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::DropLink { peer_id, tx });
    rx.recv().unwrap()
}

#[test]
fn ingress_table_validates_parent_directory_and_preexisting_objects() {
    let root = make_0700_dir("fmesh-ing-fs-");

    // 1. Non-existent parent rejected cleanly.
    let missing_parent = root.path().join("does-not-exist").join("p1.sock");
    let mut table = SshIngressTable::new();
    assert_eq!(
        table.prepare_bind(1, &missing_parent).err(),
        Some(SshIngressError::ParentMissing)
    );
    assert!(table.is_empty());

    // 2. Unsafe parent modes (0755, 0777, 0711) rejected cleanly.
    for mode in [0o755u32, 0o777, 0o711, 0o750] {
        let dir = root.path().join(format!("mode-{mode:o}"));
        std::fs::create_dir(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
        let sock = dir.join("p1.sock");
        assert_eq!(
            table.prepare_bind(1, &sock).err(),
            Some(SshIngressError::ParentUnsafePermissions),
            "mode {mode:o} must be rejected"
        );
        assert!(!sock.exists());
    }

    // 3. Symlink parent rejected even if target directory has 0700.
    let real_0700 = root.path().join("real-0700");
    std::fs::create_dir(&real_0700).unwrap();
    std::fs::set_permissions(&real_0700, std::fs::Permissions::from_mode(0o700)).unwrap();
    let link_parent = root.path().join("link-parent");
    std::os::unix::fs::symlink(&real_0700, &link_parent).unwrap();
    assert_eq!(
        table.prepare_bind(1, &link_parent.join("p1.sock")).err(),
        Some(SshIngressError::ParentNotDirectory)
    );

    // 4. Pre-existing regular file is rejected AND untouched.
    let reg_path = real_0700.join("existing-file.sock");
    std::fs::write(&reg_path, b"canary-keep-me").unwrap();
    assert_eq!(
        table.prepare_bind(1, &reg_path).err(),
        Some(SshIngressError::PathAlreadyExists)
    );
    assert_eq!(std::fs::read(&reg_path).unwrap(), b"canary-keep-me");

    // 5. Pre-existing Unix socket is rejected AND untouched (same inode preserved).
    let pre_sock = real_0700.join("existing-listener.sock");
    let _foreign_listener = UnixListener::bind(&pre_sock).unwrap();
    let pre_meta = std::fs::symlink_metadata(&pre_sock).unwrap();
    assert_eq!(
        table.prepare_bind(1, &pre_sock).err(),
        Some(SshIngressError::PathAlreadyExists)
    );
    let post_meta = std::fs::symlink_metadata(&pre_sock).unwrap();
    assert_eq!(
        (pre_meta.dev(), pre_meta.ino()),
        (post_meta.dev(), post_meta.ino())
    );

    // 6. Pre-existing symlink (even dangling) is rejected AND untouched.
    let pre_sym = real_0700.join("existing-symlink.sock");
    std::os::unix::fs::symlink("/nonexistent/target", &pre_sym).unwrap();
    assert_eq!(
        table.prepare_bind(1, &pre_sym).err(),
        Some(SshIngressError::PathAlreadyExists)
    );
    assert!(
        std::fs::symlink_metadata(&pre_sym)
            .unwrap()
            .file_type()
            .is_symlink()
    );

    // 7. Pre-existing directory at socket_path is rejected AND untouched.
    let pre_dir = real_0700.join("existing-dir.sock");
    std::fs::create_dir(&pre_dir).unwrap();
    assert_eq!(
        table.prepare_bind(1, &pre_dir).err(),
        Some(SshIngressError::PathAlreadyExists)
    );
    assert!(pre_dir.is_dir());

    // 8. Error Debug/Display never leaks caller paths.
    let err_canary = root.path().join("canary_secret_dir").join("p1.sock");
    let err = table.prepare_bind(1, &err_canary).err().unwrap();
    assert!(!err.to_string().contains("canary_secret_dir"));
    assert!(!format!("{err:?}").contains("canary_secret_dir"));
}

#[test]
fn ingress_binding_redacts_debug_sets_0600_and_preserves_foreign_replacement_on_cleanup() {
    let root = make_0700_dir("fmesh-ing-own-");
    let sock_1 = root.path().join("canary_peer_1.sock");
    let sock_2 = root.path().join("canary_peer_2.sock");

    let mut table = SshIngressTable::new();
    let prep1 = table.prepare_bind(1, &sock_1).unwrap();
    let tok1 = prep1.token();
    assert!(is_ssh_ingress_token(tok1));
    assert_ne!(tok1 & !SSH_INGRESS_TOKEN_BIT, 0);
    table.commit(prep1, 1);

    let meta1 = std::fs::symlink_metadata(&sock_1).unwrap();
    assert!(meta1.file_type().is_socket());
    assert_eq!(meta1.mode() & 0o777, 0o600);

    let binding1: &SshIngressBinding = table.get_by_peer(1).unwrap();
    assert_eq!(binding1.fs_id, (meta1.dev(), meta1.ino()));
    let dbg = format!("{binding1:?}");
    assert!(!dbg.contains("canary_peer_1"));
    assert!(dbg.contains("<redacted>"));

    // Bind sock_2, then externally replace sock_1 with a regular file and sock_2 with a foreign socket.
    let prep2 = table.prepare_bind(2, &sock_2).unwrap();
    table.commit(prep2, 2);

    std::fs::remove_file(&sock_1).unwrap();
    std::fs::write(&sock_1, b"replacement-regular-file").unwrap();

    std::fs::remove_file(&sock_2).unwrap();
    let _foreign_sock2 = UnixListener::bind(&sock_2).unwrap();
    let foreign_meta2 = std::fs::symlink_metadata(&sock_2).unwrap();

    let mut reactor = faber_channel_wire::reactor::Reactor::new().unwrap();
    assert!(table.unregister_and_remove(1, &mut reactor));
    table.unregister_and_clear(&mut reactor);

    // Neither replacement object was touched by cleanup!
    assert_eq!(std::fs::read(&sock_1).unwrap(), b"replacement-regular-file");
    let after_meta2 = std::fs::symlink_metadata(&sock_2).unwrap();
    assert!(after_meta2.file_type().is_socket());
    assert_eq!(
        (after_meta2.dev(), after_meta2.ino()),
        (foreign_meta2.dev(), foreign_meta2.ino())
    );
}

#[test]
fn accept_link_ssh_preflight_idempotency_conflicts_and_canonical_duplicate_path() {
    let (dir, mut state) = make_test_node_state(0, PeerAdmission::Dynamic);
    let sock_1 = dir.path().join("p1.sock");
    let sock_2 = dir.path().join("p2.sock");
    let plain_sock = dir
        .path()
        .join("plain-3.sock")
        .to_string_lossy()
        .into_owned();

    // 1. SelfPeer rejected without FS mutation.
    assert!(cmd_accept_link_ssh(&mut state, 0, &sock_1).is_err());
    assert!(!sock_1.exists());

    // 2. Active ordinary peer 3 stays completely intact if AcceptLinkSsh preflight fails!
    state.desired_peers.insert(
        3,
        DesiredPeer {
            target: ResolvedEndpoint::Unix(plain_sock),
            tls: None,
            headers: Vec::new(),
        },
    );
    let bad_dir = dir.path().join("unsafe-0755");
    std::fs::create_dir(&bad_dir).unwrap();
    std::fs::set_permissions(&bad_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(cmd_accept_link_ssh(&mut state, 3, &bad_dir.join("p3.sock")).is_err());
    assert!(state.desired_peers.contains_key(&3));
    assert!(!state.ssh_policies.is_protected(3));

    // 3. Valid AcceptLinkSsh binds socket, installs Ingress policy, and retires ordinary state.
    assert_eq!(cmd_accept_link_ssh(&mut state, 1, &sock_1), Ok(true));
    let binding_meta = std::fs::symlink_metadata(&sock_1).unwrap();
    assert_eq!(binding_meta.mode() & 0o777, 0o600);
    let first_token = state.ssh_ingress.get_by_peer(1).unwrap().token;
    let first_gen = state.ssh_policies.get(1).unwrap().generation;

    // 4. Idempotent repeat returns Ok(false) without rebinding or changing token/generation/inode.
    assert_eq!(cmd_accept_link_ssh(&mut state, 1, &sock_1), Ok(false));
    assert_eq!(state.ssh_ingress.get_by_peer(1).unwrap().token, first_token);
    assert_eq!(state.ssh_policies.get(1).unwrap().generation, first_gen);
    let after_meta = std::fs::symlink_metadata(&sock_1).unwrap();
    assert_eq!(
        (after_meta.dev(), after_meta.ino()),
        (binding_meta.dev(), binding_meta.ino())
    );

    // 5. Conflicting path for same peer rejected cleanly without disturbing sock_1.
    let err_conflict = cmd_accept_link_ssh(&mut state, 1, &sock_2).unwrap_err();
    assert_eq!(
        err_conflict,
        "peer already has a conflicting ssh link policy; drop link first"
    );
    assert_eq!(state.ssh_ingress.get_by_peer(1).unwrap().token, first_token);

    // 6. Another peer claiming the same raw path OR canonical alias is rejected without touching peer 3!
    assert_eq!(
        cmd_accept_link_ssh(&mut state, 3, &sock_1),
        Err("ssh ingress socket path already bound".to_owned())
    );
    let canonical_sock_1 = std::fs::canonicalize(dir.path()).unwrap().join("p1.sock");
    assert_eq!(
        cmd_accept_link_ssh(&mut state, 3, &canonical_sock_1),
        Err("ssh ingress socket path already bound".to_owned())
    );
    assert!(state.desired_peers.contains_key(&3));
    assert!(!state.ssh_policies.is_protected(3));

    // 7. Peer pinned to Dial rejects AcceptLinkSsh without touching filesystem.
    state
        .configure_ssh_dial(
            4,
            SshDialProfile::new(
                "ssh://peer4.example.com:2222",
                "faber_mesh",
                "/var/lib/faber/id_ed25519",
                "/var/lib/faber/known_hosts",
            )
            .unwrap(),
        )
        .unwrap();
    let dial_sock = dir.path().join("p4.sock");
    assert_eq!(
        cmd_accept_link_ssh(&mut state, 4, &dial_sock),
        Err("peer already has a conflicting ssh link policy; drop link first".to_owned())
    );
    assert!(!dial_sock.exists());

    // 8. DropLink cleans up sock_1 and allows immediate rebind on the exact same path with strictly monotonic token & generation.
    assert!(cmd_drop_link(&mut state, 1));
    assert!(!sock_1.exists());
    assert!(!cmd_drop_link(&mut state, 1));
    assert_eq!(cmd_accept_link_ssh(&mut state, 1, &sock_1), Ok(true));
    assert!(sock_1.exists());
    let second_token = state.ssh_ingress.get_by_peer(1).unwrap().token;
    let second_gen = state.ssh_policies.get(1).unwrap().generation;
    assert!(second_token > first_token);
    assert!(second_gen > first_gen);
}

#[test]
fn stale_reactor_token_cannot_hit_new_binding_even_across_fd_reuse() {
    let (dir, mut state) = make_test_node_state(0, PeerAdmission::Dynamic);
    let sock_1 = dir.path().join("reuse-1.sock");
    let sock_2 = dir.path().join("reuse-2.sock");

    assert_eq!(cmd_accept_link_ssh(&mut state, 1, &sock_1), Ok(true));
    let old_token = state.ssh_ingress.get_by_peer(1).unwrap().token;

    // Drop peer 1 and immediately bind peer 2 (even if the OS reuses the exact same fd).
    assert!(cmd_drop_link(&mut state, 1));
    assert_eq!(cmd_accept_link_ssh(&mut state, 2, &sock_2), Ok(true));
    let new_token = state.ssh_ingress.get_by_peer(2).unwrap().token;
    assert!(new_token > old_token);

    // Queue a live client on sock_2.
    let _client = UnixStream::connect(&sock_2).unwrap();

    // Inject stale reactor event for old_token: MUST be ignored!
    state.dispatch_event_for_test(&Event::readable(old_token, false));
    assert!(state.conns.is_empty());

    // Inject real reactor event for new_token: accepts client cleanly under peer 2!
    state.dispatch_event_for_test(&Event::readable(new_token, false));
    assert_eq!(state.conns.len(), 1);
    let conn = state.conns.values().next().unwrap();
    assert_eq!(conn.role, NodeConnRole::PendingAccept);
    assert_eq!(
        conn.provenance,
        ConnProvenance::SshIngress {
            peer_id: 2,
            generation: state.ssh_policies.get(2).unwrap().generation,
        }
    );
}

#[test]
fn pending_candidate_and_per_turn_accept_bounds_enforced() {
    let (dir, mut state) = make_test_node_state(0, PeerAdmission::Dynamic);
    let sock_1 = dir.path().join("flood-1.sock");

    assert_eq!(cmd_accept_link_ssh(&mut state, 1, &sock_1), Ok(true));
    let token = state.ssh_ingress.get_by_peer(1).unwrap().token;

    // Connect more un-handshaked clients than MAX_SSH_INGRESS_ACCEPTS_PER_TURN (and > MAX_PENDING_SSH_INGRESS_PER_PEER).
    let total_clients = MAX_SSH_INGRESS_ACCEPTS_PER_TURN + 4;
    let mut clients = Vec::with_capacity(total_clients);
    for _ in 0..total_clients {
        let s = UnixStream::connect(&sock_1).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        clients.push(s);
    }

    // One reactor turn processes at most MAX_SSH_INGRESS_ACCEPTS_PER_TURN and retains at most MAX_PENDING_SSH_INGRESS_PER_PEER!
    state.dispatch_event_for_test(&Event::readable(token, false));
    assert_eq!(state.conns.len(), MAX_PENDING_SSH_INGRESS_PER_PEER);

    // Excess accepted clients from this turn were closed immediately (EOF on read).
    let mut closed_count = 0usize;
    for client in &mut clients {
        client.set_nonblocking(true).unwrap();
        let mut buf = [0u8; 8];
        if matches!(client.read(&mut buf), Ok(0)) {
            closed_count += 1;
        }
    }
    assert_eq!(
        closed_count,
        MAX_SSH_INGRESS_ACCEPTS_PER_TURN - MAX_PENDING_SSH_INGRESS_PER_PEER
    );

    // Drain remaining backlog on next turn: pending count remains capped at MAX_PENDING_SSH_INGRESS_PER_PEER.
    state.dispatch_event_for_test(&Event::readable(token, false));
    assert_eq!(state.conns.len(), MAX_PENDING_SSH_INGRESS_PER_PEER);
}

#[test]
fn two_ingress_sockets_isolate_peers_reject_cross_socket_and_ordinary_claims_and_coexist_with_tcp()
{
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = make_0700_dir("fmesh-ing-e2e-");
    let sock_1 = dir.path().join("peer1.sock");
    let sock_2 = dir.path().join("peer2.sock");

    let node = spawn_node_instance_with_options(
        0,
        ResolvedEndpoint::Tcp {
            host: "127.0.0.1".to_owned(),
            addrs: vec!["127.0.0.1:0".parse().unwrap()],
            tls: false,
        },
        vec!["@mesh/n-0:echo".to_owned()],
        None,
        None,
        Vec::new(),
        true, // PeerAdmission::Dynamic!
        None,
    )
    .unwrap();

    let primary_addr = node.bound_addr().to_owned();
    let tcp_addr = primary_addr
        .strip_prefix("tcp://")
        .expect("expected tcp:// primary listener");

    // Configure two peer-specific SSH ingress sockets. Primary bound_addr remains unchanged!
    assert_eq!(node.accept_link_ssh(1, sock_1.clone()), Ok(true));
    assert_eq!(node.accept_link_ssh(2, sock_2.clone()), Ok(true));
    assert_eq!(node.bound_addr(), primary_addr);

    // Idempotent repeat via NodeHandle returns Ok(false).
    assert_eq!(node.accept_link_ssh(1, sock_1.clone()), Ok(false));

    // 1. Authorized peers connect on their own assigned sockets.
    let p1_stream = connect_unix_hello(&sock_1, 1);
    let mut p2_stream = connect_unix_hello(&sock_2, 2);

    // 2. Cross-socket ID claims are rejected cleanly without disturbing healthy peers!
    let rogue_on_1 = UnixStream::connect(&sock_1).unwrap();
    rogue_on_1
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_stream_rejected(rogue_on_1, 2, "peer 2 claiming on sock_1");

    let rogue_on_2 = UnixStream::connect(&sock_2).unwrap();
    rogue_on_2
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_stream_rejected(rogue_on_2, 1, "peer 1 claiming on sock_2");

    // 3. Ordinary primary listener rejects SSH-pinned peer IDs even with PeerAdmission::Dynamic!
    let rogue_tcp_1 = TcpStream::connect(tcp_addr).unwrap();
    rogue_tcp_1
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_stream_rejected(rogue_tcp_1, 1, "ordinary TCP claiming SSH peer 1");

    let rogue_tcp_2 = TcpStream::connect(tcp_addr).unwrap();
    rogue_tcp_2
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_stream_rejected(rogue_tcp_2, 2, "ordinary TCP claiming SSH peer 2");

    // 4. Ordinary unpinned peer 3 connects on primary TCP listener and coexists with SSH peers!
    let mut p3_tcp = TcpStream::connect(tcp_addr).unwrap();
    p3_tcp
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    p3_tcp.write_all(&encode_hello_bytes(3)).unwrap();
    let p3_hello = read_one_frame(&mut p3_tcp)
        .unwrap()
        .expect("ordinary TCP peer 3 should be admitted");
    assert_eq!(p3_hello.kind, FrameKind::Hello);

    // 5. Saturate sock_1 with pending un-handshaked clients; ordinary TCP peer 3 and peer 2 still serve RPCs!
    let mut idle_pending = Vec::new();
    for _ in 0..MAX_PENDING_SSH_INGRESS_PER_PEER {
        idle_pending.push(UnixStream::connect(&sock_1).unwrap());
    }

    send_open_rpc(&mut p2_stream, 2, "@mesh/n-0:echo", "from-ssh-2");
    send_open_rpc(&mut p3_tcp, 2, "@mesh/n-0:echo", "from-tcp-3");

    let mut replied = 0usize;
    let deadline = Instant::now() + Duration::from_secs(3);
    while replied < 2 && Instant::now() < deadline {
        for ev in node.next_events(25, 8) {
            if ev.get_str("kind") == Some("request") {
                let in_id = ev.get_i64("in_id").unwrap();
                let payload = ev.get_str("payload").unwrap();
                let (tx, rx) = mpsc::channel();
                assert!(node.send_cmd(NodeCmd::Reply {
                    in_id,
                    payload: Value::Str(format!("ok:{payload}")),
                    tx,
                }));
                assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
                replied += 1;
            }
        }
    }
    assert_eq!(replied, 2);
    assert_eq!(wait_for_reply_item(&mut p2_stream, 2), "ok:from-ssh-2");
    assert_eq!(wait_for_reply_item(&mut p3_tcp, 2), "ok:from-tcp-3");

    // 6. Helper disconnect on sock_2 keeps sock_2 & SSH policy alive and allows fresh reconnect!
    drop(p2_stream);
    std::thread::sleep(Duration::from_millis(20));
    let mut p2_reconnected = connect_unix_hello(&sock_2, 2);
    send_open_rpc(&mut p2_reconnected, 4, "@mesh/n-0:echo", "reconnected-2");
    let mut got_reconnected_req = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while !got_reconnected_req && Instant::now() < deadline {
        for ev in node.next_events(25, 8) {
            if ev.get_str("kind") == Some("request") {
                let in_id = ev.get_i64("in_id").unwrap();
                let payload = ev.get_str("payload").unwrap();
                let (tx, rx) = mpsc::channel();
                assert!(node.send_cmd(NodeCmd::Reply {
                    in_id,
                    payload: Value::Str(format!("ok:{payload}")),
                    tx,
                }));
                assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Ok(())));
                got_reconnected_req = true;
            }
        }
    }
    assert!(got_reconnected_req);
    assert_eq!(
        wait_for_reply_item(&mut p2_reconnected, 4),
        "ok:reconnected-2"
    );

    // 7. Also verify ordinary primary Unix listener rejects SSH-pinned peer even under Dynamic!
    drop(p1_stream);
    drop(idle_pending);
    drop(p2_reconnected);
    drop(p3_tcp);
    node.stop();
    assert!(!sock_1.exists(), "Stop must remove verified sock_1");
    assert!(!sock_2.exists(), "Stop must remove verified sock_2");

    // Immediate restart on exact same ingress paths succeeds cleanly!
    let primary_unix = dir.path().join("primary-unix.sock");
    let node_unix = spawn_node_instance_with_options(
        0,
        ResolvedEndpoint::Unix(primary_unix.to_string_lossy().into_owned()),
        vec!["@mesh/n-0:echo".to_owned()],
        None,
        None,
        Vec::new(),
        true,
        None,
    )
    .unwrap();
    assert_eq!(node_unix.accept_link_ssh(1, sock_1.clone()), Ok(true));
    let rogue_primary_unix = UnixStream::connect(&primary_unix).unwrap();
    rogue_primary_unix
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_stream_rejected(rogue_primary_unix, 1, "ordinary Unix claiming SSH peer 1");

    // Explicit DropLink removes sock_1 while node stays up and allows immediate rebind on sock_1.
    let (tx_drop, rx_drop) = mpsc::channel();
    assert!(node_unix.send_cmd(NodeCmd::DropLink {
        peer_id: 1,
        tx: tx_drop,
    }));
    assert_eq!(rx_drop.recv().unwrap(), true);
    assert!(!sock_1.exists());
    assert_eq!(node_unix.accept_link_ssh(1, sock_1.clone()), Ok(true));
    assert!(sock_1.exists());
    let _p1_after_drop = connect_unix_hello(&sock_1, 1);

    node_unix.stop();
    assert!(!sock_1.exists());
    crate::mesh::reset_handles();
}
