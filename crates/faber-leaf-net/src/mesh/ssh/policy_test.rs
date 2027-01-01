use super::{
    SshConfigureOutcome, SshDialProfile, SshLinkRole, SshPeerTarget, SshPolicyError, SshPolicyTable,
};
use crate::channel::transport::{ResolvedEndpoint, TransportStream};
use crate::mesh::node::{NodeState, PeerAdmission};
use crate::mesh::types::{
    ConnProvenance, DesiredPeer, NodeCmd, NodeConn, NodeConnRole, WirePacket,
};
use faber_channel_wire::protocol::{FrameKind, RawFrame, Value, encode_value_vec};
use faber_channel_wire::sys::set_nonblocking;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::mpsc;

fn test_dial_profile(host: &str) -> SshDialProfile {
    SshDialProfile::new(
        &format!("ssh://{host}:2222"),
        "faber_mesh",
        "/var/lib/faber/id_ed25519",
        "/var/lib/faber/known_hosts",
    )
    .unwrap()
}

fn hello_packet(peer_id: u16) -> WirePacket {
    let payload = encode_value_vec(&Value::Map(vec![
        ("kind".to_owned(), Value::Str("mesh".to_owned())),
        ("lsa_endpoints".to_owned(), Value::Int(1)),
        ("lsa_names".to_owned(), Value::Int(1)),
        ("node_id".to_owned(), Value::Int(i64::from(peer_id))),
    ]));
    WirePacket::from_raw_frame(&RawFrame {
        kind: FrameKind::Hello,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 0,
        seq: 0,
        deadline_ms: 0,
        route: String::new(),
        payload,
    })
    .unwrap()
}

fn make_test_node(my_id: u16, admission: PeerAdmission) -> (tempfile::TempDir, NodeState) {
    let dir = tempfile::Builder::new()
        .prefix("fmesh-ssh-policy-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir
        .path()
        .join(format!("node-{my_id}.sock"))
        .to_string_lossy()
        .into_owned();
    let mut state = NodeState::new_for_test(my_id, &ResolvedEndpoint::Unix(sock)).unwrap();
    state.peer_admission = admission;
    (dir, state)
}

fn register_pair_conn(
    state: &mut NodeState,
    role: NodeConnRole,
    provenance: ConnProvenance,
) -> (u64, UnixStream) {
    let (local, remote) = UnixStream::pair().unwrap();
    set_nonblocking(local.as_raw_fd_for_test()).unwrap();
    let cid = state.next_conn_id;
    state.next_conn_id = state.next_conn_id.saturating_add(1);
    state
        .reactor
        .add_read(local.as_raw_fd_for_test(), cid)
        .unwrap();
    let mut conn = NodeConn::with_provenance(cid, TransportStream::Unix(local), role, provenance);
    if let NodeConnRole::Mesh { peer_id, .. } = &conn.role {
        conn.init_parity(state.my_id, *peer_id);
    }
    state.register_conn(conn);
    (cid, remote)
}

trait TestFdExt {
    fn as_raw_fd_for_test(&self) -> std::os::unix::io::RawFd;
}

impl TestFdExt for UnixStream {
    fn as_raw_fd_for_test(&self) -> std::os::unix::io::RawFd {
        std::os::unix::io::AsRawFd::as_raw_fd(self)
    }
}

fn cmd_add_link(state: &mut NodeState, peer_id: u16, sock_path: &str) -> Result<bool, String> {
    let (tx, rx) = mpsc::channel();
    state.handle_cmd(NodeCmd::AddLink {
        peer_id,
        target: ResolvedEndpoint::Unix(sock_path.to_owned()),
        tls: None,
        headers: Vec::new(),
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
fn policy_table_generations_attempts_and_provenance_validation() {
    let mut table = SshPolicyTable::new();
    assert!(table.is_empty());
    assert!(!table.is_protected(2));
    assert!(table.validate_hello_provenance(2, ConnProvenance::Ordinary));
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 1,
            attempt_id: 1,
        }
    ));
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshIngress {
            peer_id: 2,
            generation: 1,
        }
    ));

    let dial_profile = test_dial_profile("peer2.example.com");
    let out1 = table
        .configure(2, SshPeerTarget::Dial(dial_profile.clone()))
        .unwrap();
    assert_eq!(out1, SshConfigureOutcome::Installed { generation: 1 });
    assert_eq!(out1.generation(), 1);
    assert!(table.is_protected(2));
    assert_eq!(table.len(), 1);
    assert_eq!(table.get(2).unwrap().role(), SshLinkRole::Dial);

    // Idempotent repeat configure keeps generation 1.
    assert_eq!(
        table
            .configure(2, SshPeerTarget::Dial(dial_profile))
            .unwrap(),
        SshConfigureOutcome::AlreadyConfigured { generation: 1 }
    );

    // Conflicting Dial profile or Ingress role rejected without mutation.
    assert_eq!(
        table.configure(
            2,
            SshPeerTarget::Dial(test_dial_profile("other.example.com"))
        ),
        Err(SshPolicyError::RoleConflict)
    );
    assert_eq!(
        table.configure(
            2,
            SshPeerTarget::ingress("/var/run/faber/peer2.sock").unwrap()
        ),
        Err(SshPolicyError::RoleConflict)
    );
    assert_eq!(table.get(2).unwrap().generation, 1);

    // Without an allocated attempt, SshDial provenance is rejected.
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 1,
            attempt_id: 1,
        }
    ));

    let (gen1, att1) = table.allocate_attempt(2).unwrap();
    assert_eq!((gen1, att1), (1, 1));
    assert!(table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 1,
            attempt_id: att1,
        }
    ));
    // Reject wrong peer_id, stale gen, Ordinary, and SshIngress.
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 3,
            generation: 1,
            attempt_id: att1,
        }
    ));
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 0,
            attempt_id: att1,
        }
    ));
    assert!(!table.validate_hello_provenance(2, ConnProvenance::Ordinary));
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshIngress {
            peer_id: 2,
            generation: 1,
        }
    ));

    // Allocating a second attempt supersedes the first.
    let (gen1b, att2) = table.allocate_attempt(2).unwrap();
    assert_eq!(gen1b, 1);
    assert_ne!(att1, att2);
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 1,
            attempt_id: att1,
        }
    ));
    assert!(table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 1,
            attempt_id: att2,
        }
    ));

    // Clearing stale attempt is false; clearing active attempt invalidates it.
    assert!(!table.clear_attempt(2, att1));
    assert!(table.clear_attempt(2, att2));
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 1,
            attempt_id: att2,
        }
    ));

    // Remove and re-configure same peer_id as Ingress: generation strictly increases!
    assert!(table.remove(2).is_some());
    assert!(!table.is_protected(2));
    let out2 = table
        .configure(
            2,
            SshPeerTarget::ingress("/var/run/faber/peer2.sock").unwrap(),
        )
        .unwrap();
    assert_eq!(out2, SshConfigureOutcome::Installed { generation: 2 });
    assert!(table.allocate_attempt(2).is_none());
    assert!(table.validate_hello_provenance(
        2,
        ConnProvenance::SshIngress {
            peer_id: 2,
            generation: 2,
        }
    ));
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshIngress {
            peer_id: 2,
            generation: 1,
        }
    ));
    assert!(!table.validate_hello_provenance(
        2,
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: 2,
            attempt_id: att2,
        }
    ));
    assert!(!table.validate_hello_provenance(2, ConnProvenance::Ordinary));

    // clear() drops policies without resetting generation counter.
    table.clear();
    assert!(table.is_empty());
    let out3 = table
        .configure(
            5,
            SshPeerTarget::ingress("/var/run/faber/peer5.sock").unwrap(),
        )
        .unwrap();
    assert_eq!(out3, SshConfigureOutcome::Installed { generation: 3 });
}

#[test]
fn policy_errors_and_debug_redact_caller_paths_and_secrets() {
    let secret_socket = "/var/secret_canary_dir/peer-99.sock";
    let secret_host = "secret-canary.internal.example";
    let secret_login = "canary_ssh_user";
    let secret_key = "/var/secret_canary_dir/id_ed25519";
    let secret_kh = "/var/secret_canary_dir/known_hosts";

    let dial_profile = SshDialProfile::new(
        &format!("ssh://{secret_host}:2222"),
        secret_login,
        secret_key,
        secret_kh,
    )
    .unwrap();
    let mut table = SshPolicyTable::new();
    table
        .configure(1, SshPeerTarget::Dial(dial_profile))
        .unwrap();
    table
        .configure(2, SshPeerTarget::ingress(secret_socket).unwrap())
        .unwrap();

    let dbg_table = format!("{table:?}");
    for secret in [
        secret_socket,
        secret_host,
        secret_login,
        secret_key,
        secret_kh,
    ] {
        assert!(
            !dbg_table.contains(secret),
            "SshPolicyTable Debug leaked {secret}: {dbg_table}"
        );
    }

    for err in [
        SshPolicyError::SelfPeer,
        SshPolicyError::InvalidSocketPath,
        SshPolicyError::RoleConflict,
    ] {
        let display = format!("{err}");
        let debug = format!("{err:?}");
        assert!(!display.contains('/'));
        assert!(!debug.contains('/'));
        assert_ne!(display, "");
    }

    let (_dir, mut state) = make_test_node(1, PeerAdmission::DesiredOnly);
    let canary_rel_path = "relative_canary_secret_dir/peer.sock";
    let err = state
        .configure_ssh_ingress(2, PathBuf::from(canary_rel_path))
        .unwrap_err();
    assert!(!format!("{err}").contains("canary_secret"));
    assert!(!format!("{err:?}").contains("canary_secret"));
}

#[test]
fn ingress_socket_path_validation_rejects_unsafe_paths() {
    let bad_paths = [
        "",
        "peer.sock",
        "./peer.sock",
        "/",
        "/tmp/",
        "/tmp/~/peer.sock",
        "/tmp/../peer.sock",
        "/tmp/./peer.sock",
        "/tmp//peer.sock",
        "/tmp/peer\0.sock",
        "/tmp/peer\n.sock",
    ];
    for bad in bad_paths {
        assert_eq!(
            SshPeerTarget::ingress(bad),
            Err(SshPolicyError::InvalidSocketPath),
            "expected InvalidSocketPath for {bad:?}"
        );
    }
    assert!(SshPeerTarget::ingress("/tmp/faber-peer-2.sock").is_ok());
}

#[test]
fn protected_dial_peer_rejects_ordinary_and_stale_hellos_without_losing_collision() {
    for admission in [PeerAdmission::DesiredOnly, PeerAdmission::Dynamic] {
        // my_id = 10 > peer_id = 2: RFC 4271 would normally drop outbound dial on ordinary inbound!
        let (_dir, mut state) = make_test_node(10, admission);
        let outcome = state
            .configure_ssh_dial(2, test_dial_profile("peer2.example.com"))
            .unwrap();
        let generation = outcome.generation();
        let (alloc_gen, attempt_id) = state.ssh_policies.allocate_attempt(2).unwrap();
        assert_eq!(alloc_gen, generation);

        // Pending outbound SSH dial connection for peer 2.
        let (ssh_cid, _ssh_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::Mesh {
                peer_id: 2,
                handshake_done: false,
            },
            ConnProvenance::SshDial {
                peer_id: 2,
                generation,
                attempt_id,
            },
        );
        state.pending_dials.insert(2);

        // 1. Ordinary inbound Hello claiming peer 2 must be rejected even under Dynamic admission
        //    and must NOT drop pending_dials or ssh_cid!
        let (ord_in_cid, _ord_in_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::PendingAccept,
            ConnProvenance::Ordinary,
        );
        state.handle_packet(ord_in_cid, hello_packet(2));
        assert!(!state.conns.contains_key(&ord_in_cid));
        assert!(!state.peer_to_conn.contains_key(&2));
        assert!(state.pending_dials.contains(&2));
        assert!(state.conns.contains_key(&ssh_cid));

        // 2. SshIngress provenance on a Dial-pinned peer (direction mismatch) must be rejected.
        let (ing_cid, _ing_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::PendingAccept,
            ConnProvenance::SshIngress {
                peer_id: 2,
                generation,
            },
        );
        state.handle_packet(ing_cid, hello_packet(2));
        assert!(!state.conns.contains_key(&ing_cid));
        assert!(!state.peer_to_conn.contains_key(&2));

        // 3. Outbound SshDial claiming wrong peer_id in Hello must be rejected.
        let (wrong_cid, _wrong_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::Mesh {
                peer_id: 2,
                handshake_done: false,
            },
            ConnProvenance::SshDial {
                peer_id: 2,
                generation,
                attempt_id,
            },
        );
        state.handle_packet(wrong_cid, hello_packet(3));
        assert!(!state.conns.contains_key(&wrong_cid));
        assert!(!state.peer_to_conn.contains_key(&2));

        // 4. Stale attempt_id or stale generation must be rejected.
        let (stale_att_cid, _stale_att_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::Mesh {
                peer_id: 2,
                handshake_done: false,
            },
            ConnProvenance::SshDial {
                peer_id: 2,
                generation,
                attempt_id: attempt_id + 99,
            },
        );
        state.handle_packet(stale_att_cid, hello_packet(2));
        assert!(!state.conns.contains_key(&stale_att_cid));
        assert!(!state.peer_to_conn.contains_key(&2));

        let (stale_gen_cid, _stale_gen_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::Mesh {
                peer_id: 2,
                handshake_done: false,
            },
            ConnProvenance::SshDial {
                peer_id: 2,
                generation: generation - 1,
                attempt_id,
            },
        );
        state.handle_packet(stale_gen_cid, hello_packet(2));
        assert!(!state.conns.contains_key(&stale_gen_cid));
        assert!(!state.peer_to_conn.contains_key(&2));

        // 5. Authorized SshDial completes Hello cleanly even though my_id (10) > peer_id (2)!
        state.handle_packet(ssh_cid, hello_packet(2));
        assert_eq!(state.peer_to_conn.get(&2), Some(&ssh_cid));
        assert!(!state.pending_dials.contains(&2));
        assert!(matches!(
            state.conns.get(&ssh_cid).map(|c| &c.role),
            Some(NodeConnRole::Mesh {
                peer_id: 2,
                handshake_done: true
            })
        ));

        // 6. Late ordinary inbound Hello cannot evict healthy protected peer 2!
        let (evict_cid, _evict_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::PendingAccept,
            ConnProvenance::Ordinary,
        );
        state.handle_packet(evict_cid, hello_packet(2));
        assert!(!state.conns.contains_key(&evict_cid));
        assert_eq!(state.peer_to_conn.get(&2), Some(&ssh_cid));
        assert!(state.conns.contains_key(&ssh_cid));
    }
}

#[test]
fn protected_ingress_peer_enforces_provenance_and_admits_under_desired_only() {
    for admission in [PeerAdmission::DesiredOnly, PeerAdmission::Dynamic] {
        let (dir, mut state) = make_test_node(1, admission);
        let ingress_sock = dir.path().join("ingress-peer-4.sock");
        let outcome = state.configure_ssh_ingress(4, ingress_sock).unwrap();
        let generation = outcome.generation();

        // Ingress peer is never added to desired_peers.
        assert!(!state.desired_peers.contains_key(&4));

        // 1. Ordinary inbound Hello for peer 4 rejected under both DesiredOnly and Dynamic.
        let (ord_cid, _ord_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::PendingAccept,
            ConnProvenance::Ordinary,
        );
        state.handle_packet(ord_cid, hello_packet(4));
        assert!(!state.conns.contains_key(&ord_cid));
        assert!(!state.peer_to_conn.contains_key(&4));

        // 2. SshIngress connection claiming wrong peer_id in Hello rejected.
        let (wrong_cid, _wrong_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::PendingAccept,
            ConnProvenance::SshIngress {
                peer_id: 4,
                generation,
            },
        );
        state.handle_packet(wrong_cid, hello_packet(5));
        assert!(!state.conns.contains_key(&wrong_cid));
        assert!(!state.peer_to_conn.contains_key(&5));
        assert!(!state.peer_to_conn.contains_key(&4));

        // 3. Stale generation SshIngress rejected.
        let (stale_cid, _stale_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::PendingAccept,
            ConnProvenance::SshIngress {
                peer_id: 4,
                generation: generation - 1,
            },
        );
        state.handle_packet(stale_cid, hello_packet(4));
        assert!(!state.conns.contains_key(&stale_cid));

        // 4. Direction mismatch (SshDial on Ingress-pinned peer) rejected.
        let (dial_cid, _dial_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::Mesh {
                peer_id: 4,
                handshake_done: false,
            },
            ConnProvenance::SshDial {
                peer_id: 4,
                generation,
                attempt_id: 1,
            },
        );
        state.handle_packet(dial_cid, hello_packet(4));
        assert!(!state.conns.contains_key(&dial_cid));

        // 5. Authorized SshIngress accepted even when PeerAdmission::DesiredOnly!
        let (ok_cid, _ok_remote) = register_pair_conn(
            &mut state,
            NodeConnRole::PendingAccept,
            ConnProvenance::SshIngress {
                peer_id: 4,
                generation,
            },
        );
        state.handle_packet(ok_cid, hello_packet(4));
        assert_eq!(state.peer_to_conn.get(&4), Some(&ok_cid));
        assert!(matches!(
            state.conns.get(&ok_cid).map(|c| &c.role),
            Some(NodeConnRole::Mesh {
                peer_id: 4,
                handshake_done: true
            })
        ));
    }
}

#[test]
fn plain_to_ssh_transition_retires_ordinary_state_and_guards_add_link() {
    let (dir, mut state) = make_test_node(1, PeerAdmission::DesiredOnly);
    let dead_sock = dir
        .path()
        .join("unreachable.sock")
        .to_string_lossy()
        .into_owned();

    // Install ordinary desired peer + pending dial + live ordinary connection for peer 2.
    state.desired_peers.insert(
        2,
        DesiredPeer {
            target: ResolvedEndpoint::Unix(dead_sock.clone()),
            tls: None,
            headers: Vec::new(),
        },
    );
    let (ord_pending_cid, _r1) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 2,
            handshake_done: false,
        },
        ConnProvenance::Ordinary,
    );
    state.pending_dials.insert(2);

    let (ord_live_cid, _r2) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 2,
            handshake_done: true,
        },
        ConnProvenance::Ordinary,
    );
    state.peer_to_conn.insert(2, ord_live_cid);

    // Transition peer 2 from plain to SSH Dial.
    let profile = test_dial_profile("peer2.example.com");
    let out = state.configure_ssh_dial(2, profile.clone()).unwrap();
    assert_eq!(out, SshConfigureOutcome::Installed { generation: 1 });
    assert!(!state.desired_peers.contains_key(&2));
    assert!(!state.pending_dials.contains(&2));
    assert!(!state.conns.contains_key(&ord_pending_cid));
    assert!(!state.conns.contains_key(&ord_live_cid));
    assert!(!state.peer_to_conn.contains_key(&2));
    assert!(state.ssh_policies.is_protected(2));

    // Ordinary retry loop must never touch or dial SSH peers.
    state.retry_desired_peers();
    assert!(!state.pending_dials.contains(&2));
    assert!(state.conns.is_empty());

    // Ordinary AddLink is now rejected while leaving SSH policy intact.
    let err = cmd_add_link(&mut state, 2, &dead_sock).unwrap_err();
    assert_eq!(
        err,
        "peer requires SSH; drop link before changing transport"
    );
    assert!(state.ssh_policies.is_protected(2));
    assert!(!state.desired_peers.contains_key(&2));

    // Idempotent repeat configure returns AlreadyConfigured without disturbing an active SSH link.
    let (gen1, att1) = state.ssh_policies.allocate_attempt(2).unwrap();
    let (ssh_cid, _r3) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 2,
            handshake_done: false,
        },
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: gen1,
            attempt_id: att1,
        },
    );
    state.handle_packet(ssh_cid, hello_packet(2));
    assert_eq!(state.peer_to_conn.get(&2), Some(&ssh_cid));

    assert_eq!(
        state.configure_ssh_dial(2, profile).unwrap(),
        SshConfigureOutcome::AlreadyConfigured { generation: gen1 }
    );
    assert_eq!(state.peer_to_conn.get(&2), Some(&ssh_cid));
    assert!(state.conns.contains_key(&ssh_cid));

    // Ordinary AddLink still rejected while active SSH link stays up.
    assert!(cmd_add_link(&mut state, 2, &dead_sock).is_err());
    assert_eq!(state.peer_to_conn.get(&2), Some(&ssh_cid));
}

#[test]
fn failed_preflight_leaves_plain_and_ssh_state_intact() {
    let (dir, mut state) = make_test_node(1, PeerAdmission::DesiredOnly);
    let plain_sock = dir
        .path()
        .join("plain-3.sock")
        .to_string_lossy()
        .into_owned();
    let ingress_sock = dir.path().join("ingress-4.sock");

    // Active plain peer 3.
    state.desired_peers.insert(
        3,
        DesiredPeer {
            target: ResolvedEndpoint::Unix(plain_sock),
            tls: None,
            headers: Vec::new(),
        },
    );
    let (plain_cid, _r3) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 3,
            handshake_done: true,
        },
        ConnProvenance::Ordinary,
    );
    state.peer_to_conn.insert(3, plain_cid);

    // SelfPeer preflight failure.
    assert_eq!(
        state.configure_ssh_dial(1, test_dial_profile("self.example.com")),
        Err(SshPolicyError::SelfPeer)
    );
    assert_eq!(
        state.configure_ssh_ingress(1, ingress_sock.clone()),
        Err(SshPolicyError::SelfPeer)
    );

    // Invalid socket path preflight failure on existing plain peer 3 must NOT touch peer 3!
    assert_eq!(
        state.configure_ssh_ingress(3, PathBuf::from("../relative.sock")),
        Err(SshPolicyError::InvalidSocketPath)
    );
    assert!(!state.ssh_policies.is_protected(3));
    assert!(state.desired_peers.contains_key(&3));
    assert_eq!(state.peer_to_conn.get(&3), Some(&plain_cid));
    assert!(state.conns.contains_key(&plain_cid));

    // Active SSH Ingress peer 4.
    let gen4 = state
        .configure_ssh_ingress(4, ingress_sock)
        .unwrap()
        .generation();
    let (ssh4_cid, _r4) = register_pair_conn(
        &mut state,
        NodeConnRole::PendingAccept,
        ConnProvenance::SshIngress {
            peer_id: 4,
            generation: gen4,
        },
    );
    state.handle_packet(ssh4_cid, hello_packet(4));
    assert_eq!(state.peer_to_conn.get(&4), Some(&ssh4_cid));

    // Conflicting Dial role or different socket path leaves peer 4 SSH policy & link intact.
    assert_eq!(
        state.configure_ssh_dial(4, test_dial_profile("peer4.example.com")),
        Err(SshPolicyError::RoleConflict)
    );
    assert_eq!(
        state.configure_ssh_ingress(4, dir.path().join("other-4.sock")),
        Err(SshPolicyError::RoleConflict)
    );
    assert_eq!(state.ssh_policies.get(4).unwrap().generation, gen4);
    assert_eq!(state.peer_to_conn.get(&4), Some(&ssh4_cid));
    assert!(state.conns.contains_key(&ssh4_cid));
}

#[test]
fn remote_disconnect_keeps_ssh_pin_while_explicit_drop_link_allows_reuse() {
    let (dir, mut state) = make_test_node(1, PeerAdmission::Dynamic);
    let ingress_sock = dir.path().join("ingress-2.sock");
    let plain_sock = dir
        .path()
        .join("plain-2.sock")
        .to_string_lossy()
        .into_owned();

    // Pin peer 2 to Dial and bring link up.
    let gen1 = state
        .configure_ssh_dial(2, test_dial_profile("peer2.example.com"))
        .unwrap()
        .generation();
    let (_, att1) = state.ssh_policies.allocate_attempt(2).unwrap();
    let (ssh_cid, _r1) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 2,
            handshake_done: false,
        },
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: gen1,
            attempt_id: att1,
        },
    );
    state.handle_packet(ssh_cid, hello_packet(2));
    assert_eq!(state.peer_to_conn.get(&2), Some(&ssh_cid));

    // Simulate remote disconnect via drop_conn: connection gone, SSH pin stays!
    state.drop_conn(ssh_cid);
    assert!(!state.peer_to_conn.contains_key(&2));
    assert!(state.ssh_policies.is_protected(2));

    // Ordinary inbound Hello still cannot sneak in while disconnected.
    let (ord_cid, _r2) = register_pair_conn(
        &mut state,
        NodeConnRole::PendingAccept,
        ConnProvenance::Ordinary,
    );
    state.handle_packet(ord_cid, hello_packet(2));
    assert!(!state.conns.contains_key(&ord_cid));
    assert!(!state.peer_to_conn.contains_key(&2));

    // Explicit DropLink removes SSH requirement and reports true even when disconnected.
    assert!(cmd_drop_link(&mut state, 2));
    assert!(!state.ssh_policies.is_protected(2));
    assert!(!cmd_drop_link(&mut state, 2));

    // Late Hello from the dropped generation/attempt is rejected after DropLink!
    let (late_old_cid, _r3) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 2,
            handshake_done: false,
        },
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: gen1,
            attempt_id: att1,
        },
    );
    state.handle_packet(late_old_cid, hello_packet(2));
    assert!(!state.conns.contains_key(&late_old_cid));
    assert!(!state.peer_to_conn.contains_key(&2));

    // Reuse peer 2 as an ordinary peer via AddLink.
    assert_eq!(cmd_add_link(&mut state, 2, &plain_sock), Ok(true));
    assert!(state.desired_peers.contains_key(&2));
    let (ord_ok_cid, _r4) = register_pair_conn(
        &mut state,
        NodeConnRole::PendingAccept,
        ConnProvenance::Ordinary,
    );
    state.handle_packet(ord_ok_cid, hello_packet(2));
    assert_eq!(state.peer_to_conn.get(&2), Some(&ord_ok_cid));

    // Drop ordinary link and re-pin peer 2 to Ingress with strictly higher generation.
    assert!(cmd_drop_link(&mut state, 2));
    let gen2 = state
        .configure_ssh_ingress(2, ingress_sock)
        .unwrap()
        .generation();
    assert!(gen2 > gen1);

    // Late Hello from gen1 SshDial is rejected against gen2 Ingress!
    let (late_dial_cid, _r5) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 2,
            handshake_done: false,
        },
        ConnProvenance::SshDial {
            peer_id: 2,
            generation: gen1,
            attempt_id: att1,
        },
    );
    state.handle_packet(late_dial_cid, hello_packet(2));
    assert!(!state.conns.contains_key(&late_dial_cid));

    // Explicit DropLink also drops an active SshIngress link cleanly.
    let (ing_cid, _r6) = register_pair_conn(
        &mut state,
        NodeConnRole::PendingAccept,
        ConnProvenance::SshIngress {
            peer_id: 2,
            generation: gen2,
        },
    );
    state.handle_packet(ing_cid, hello_packet(2));
    assert_eq!(state.peer_to_conn.get(&2), Some(&ing_cid));
    assert!(cmd_drop_link(&mut state, 2));
    assert!(!state.conns.contains_key(&ing_cid));
    assert!(!state.peer_to_conn.contains_key(&2));
    assert!(!state.ssh_policies.is_protected(2));
}

#[test]
fn ordinary_and_ssh_peers_coexist_and_stop_clears_policies() {
    let (dir, mut state) = make_test_node(1, PeerAdmission::DesiredOnly);
    let plain_sock = dir
        .path()
        .join("plain-3.sock")
        .to_string_lossy()
        .into_owned();
    let ingress_sock = dir.path().join("ingress-5.sock");

    // Ordinary peer 3.
    assert_eq!(cmd_add_link(&mut state, 3, &plain_sock), Ok(true));
    let (ord_cid, _r3) = register_pair_conn(
        &mut state,
        NodeConnRole::PendingAccept,
        ConnProvenance::Ordinary,
    );
    state.handle_packet(ord_cid, hello_packet(3));
    assert_eq!(state.peer_to_conn.get(&3), Some(&ord_cid));
    assert!(state.conns.get(&ord_cid).unwrap().lsa_endpoints);
    assert!(state.conns.get(&ord_cid).unwrap().lsa_names);

    // SSH Dial peer 4.
    let gen4 = state
        .configure_ssh_dial(4, test_dial_profile("peer4.example.com"))
        .unwrap()
        .generation();
    let (_, att4) = state.ssh_policies.allocate_attempt(4).unwrap();
    let (dial_cid, _r4) = register_pair_conn(
        &mut state,
        NodeConnRole::Mesh {
            peer_id: 4,
            handshake_done: false,
        },
        ConnProvenance::SshDial {
            peer_id: 4,
            generation: gen4,
            attempt_id: att4,
        },
    );
    state.handle_packet(dial_cid, hello_packet(4));
    assert_eq!(state.peer_to_conn.get(&4), Some(&dial_cid));

    // SSH Ingress peer 5.
    let gen5 = state
        .configure_ssh_ingress(5, ingress_sock)
        .unwrap()
        .generation();
    let (ing_cid, _r5) = register_pair_conn(
        &mut state,
        NodeConnRole::PendingAccept,
        ConnProvenance::SshIngress {
            peer_id: 5,
            generation: gen5,
        },
    );
    state.handle_packet(ing_cid, hello_packet(5));
    assert_eq!(state.peer_to_conn.get(&5), Some(&ing_cid));

    // All three links coexist in peer_to_conn while desired_peers tracks only ordinary peer 3.
    assert_eq!(state.peer_to_conn.len(), 3);
    assert_eq!(state.desired_peers.len(), 1);
    assert!(state.desired_peers.contains_key(&3));
    assert_eq!(state.ssh_policies.len(), 2);

    // Stop clears connections and SSH policies cleanly.
    let (tx_stop, rx_stop) = mpsc::channel();
    state.handle_cmd(NodeCmd::Stop { tx: tx_stop });
    rx_stop.recv().unwrap();
    assert!(state.stopping);
    assert!(state.conns.is_empty());
    assert!(state.peer_to_conn.is_empty());
    assert!(state.ssh_policies.is_empty());
}
