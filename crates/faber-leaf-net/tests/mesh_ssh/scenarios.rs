//! Multi-node live OpenSSH integration scenarios for `mesh_ssh`.

use super::nodes::{
    MeshSuiteGuard, field, field_bool, field_i64, field_str, mesh_call, next_events,
    run_roundtrip_rpc, ssh_config_arg, start_unix_node, stop_node, wait_endpoint_absent,
    wait_endpoint_present, wait_route, wait_route_absent,
};
use super::process::assert_pid_reaped;
use super::tap::{TcpSshTap, UnixFch1Tap};
use super::{SshFixtureBuilder, SshLoopbackFixture};
use faber_leaf_net::{Arg, Reply};
use std::time::{Duration, Instant};

const MESH_CONVERGE_TIMEOUT: Duration = Duration::from_secs(10);
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
const STREAM_EXCEEDING_WINDOW_CHUNKS: usize = 36; // 2.25 MiB > 2x 1 MiB initial stream window
const STREAM_MARKER_PREFIX: &[u8; 32] = b"FCH1_SSH_MARKER_STREAM_ITEM_05__";

fn assert_reaped_fixture(fixture: SshLoopbackFixture) -> Result<(), String> {
    let sshd_pid = fixture
        .sshd_pid()
        .ok_or_else(|| "expected live sshd PID".to_owned())?;
    drop(fixture);
    assert_pid_reaped(sshd_pid)
}

/// Exercise the full 7-phase two-node FCH1 lifecycle across a single real encrypted OpenSSH hop
/// (`A --(SSH)--> B`) with private Unix primary listeners on both peers.
///
/// # Errors
///
/// Returns an error if any node setup, protocol phase, security/tap assertion, or teardown fails.
pub fn drive_two_node_encrypted_hop(id_a: u16, id_b: u16) -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let na_sock = builder.socket_path("na.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;

    let key_a = builder.enroll_key("client_a", &tap_sock)?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;

    let route_a_back = "@ssh-test/peer-a:back-rpc";
    let route_b_echo = "@ssh-test/peer-b:echo-v1";
    let route_b_dyn = "@ssh-test/peer-b:dyn-route";
    let route_b_stream = "@ssh-test/peer-b:bulk-stream";
    let endpoint_b_adv = "tls://peer-b.example:9443";
    let marker_a2b_rpc = "FCH1_SSH_MARKER_A2B_RPC_PAYLOAD_01";
    let marker_b2a_rpc = "FCH1_SSH_MARKER_B2A_RPC_PAYLOAD_02";
    let marker_stream_open = "FCH1_SSH_MARKER_STREAM_OPENER_03";
    let marker_stream_send = "FCH1_SSH_MARKER_STREAM_SEND_04";

    let forbidden_markers = vec![
        b"FCH1".to_vec(),
        route_a_back.as_bytes().to_vec(),
        route_b_echo.as_bytes().to_vec(),
        route_b_dyn.as_bytes().to_vec(),
        route_b_stream.as_bytes().to_vec(),
        endpoint_b_adv.as_bytes().to_vec(),
        marker_a2b_rpc.as_bytes().to_vec(),
        marker_b2a_rpc.as_bytes().to_vec(),
        marker_stream_open.as_bytes().to_vec(),
        marker_stream_send.as_bytes().to_vec(),
        STREAM_MARKER_PREFIX.to_vec(),
    ];

    let tcp_tap = TcpSshTap::start(fixture.port(), forbidden_markers)?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_known_hosts")?;

    // Private Unix primary listeners on both peers: zero IP Mesh listeners exist on A or B.
    let h_a = start_unix_node(id_a, &na_sock, &[route_a_back])?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b_echo, route_b_stream])?;

    let b_ing_str = b_ing_sock
        .to_str()
        .ok_or_else(|| "b_ing_sock is not valid UTF-8".to_owned())?
        .to_owned();
    assert_eq!(
        mesh_call(
            "mesh:accept_link_ssh",
            &[
                Arg::Int(h_b),
                Arg::Int(i64::from(id_a)),
                Arg::Str(b_ing_str),
            ],
        )?,
        Reply::Bool(true)
    );
    let ssh_cfg = ssh_config_arg(fixture.login(), &key_a.private_key, &proxy_kh)?;
    assert_eq!(
        mesh_call(
            "mesh:add_link_ssh",
            &[
                Arg::Int(h_a),
                Arg::Int(i64::from(id_b)),
                Arg::Str(tcp_tap.endpoint()),
                ssh_cfg,
            ],
        )?,
        Reply::Bool(true)
    );

    // 1. Hello + DBD + initial route sync.
    wait_route(h_a, route_b_echo, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_b, route_a_back, 1, id_a, MESH_CONVERGE_TIMEOUT)?;
    let init_unix = unix_tap.snapshot();
    assert_eq!(init_unix.accepted_connections, 1);
    assert!(init_unix.a_to_b.hello >= 1 && init_unix.b_to_a.hello >= 1);
    assert!(init_unix.a_to_b.dbd >= 1 && init_unix.b_to_a.dbd >= 1);
    assert!(init_unix.a_to_b.lsa >= 1 && init_unix.b_to_a.lsa >= 1);
    let sec_mid = fixture.wait_for_security_evidence(1, MESH_CONVERGE_TIMEOUT)?;
    assert_eq!(sec_mid.accepted_publickey_count, 1);

    // 2. Dynamic route announcement & withdrawal.
    assert_eq!(
        mesh_call(
            "mesh:add_route",
            &[Arg::Int(h_b), Arg::Str(route_b_dyn.to_owned())],
        )?,
        Reply::Bool(true)
    );
    wait_route(h_a, route_b_dyn, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    assert_eq!(
        mesh_call(
            "mesh:remove_route",
            &[Arg::Int(h_b), Arg::Str(route_b_dyn.to_owned())],
        )?,
        Reply::Bool(true)
    );
    wait_route_absent(h_a, route_b_dyn, MESH_CONVERGE_TIMEOUT)?;

    // 3. Endpoint announcement & withdrawal.
    assert_eq!(
        mesh_call(
            "mesh:set_endpoints",
            &[Arg::Int(h_b), Arg::Strs(vec![endpoint_b_adv.to_owned()])],
        )?,
        Reply::Bool(true)
    );
    wait_endpoint_present(h_a, id_b, endpoint_b_adv, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    assert_eq!(
        mesh_call(
            "mesh:set_endpoints",
            &[Arg::Int(h_b), Arg::Strs(Vec::new())]
        )?,
        Reply::Bool(true)
    );
    wait_endpoint_absent(h_a, id_b, MESH_CONVERGE_TIMEOUT)?;

    // 4. Bidirectional RPCs over the same single SSH connection.
    run_roundtrip_rpc(
        h_a,
        h_b,
        101,
        route_b_echo,
        Arg::Str(marker_a2b_rpc.to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;
    run_roundtrip_rpc(
        h_b,
        h_a,
        202,
        route_a_back,
        Arg::Str(marker_b2a_rpc.to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;
    assert_eq!(tcp_tap.snapshot().accepted_connections, 1);

    // 5. Stream exceeding initial credit (2.25 MiB > 2x 1 MiB window) with half-close.
    let Reply::Int(stream_id) = mesh_call(
        "mesh:open",
        &[
            Arg::Int(h_a),
            Arg::Str(route_b_stream.to_owned()),
            Arg::Str(marker_stream_open.to_owned()),
        ],
    )?
    else {
        return Err("mesh:open did not return Int stream_id".to_owned());
    };
    mesh_call(
        "mesh:send",
        &[
            Arg::Int(h_a),
            Arg::Int(stream_id),
            Arg::Str(marker_stream_send.to_owned()),
        ],
    )?;
    mesh_call("mesh:finish_send", &[Arg::Int(h_a), Arg::Int(stream_id)])?;

    let stream_deadline = Instant::now() + Duration::from_secs(15);
    let mut in_id: Option<i64> = None;
    let mut got_send: Option<String> = None;
    let mut got_in_done = false;
    while !got_in_done && Instant::now() < stream_deadline {
        for ev in next_events(h_b, 20, 16)? {
            match field_str(&ev, "kind") {
                Some("request") if field_str(&ev, "route") == Some(route_b_stream) => {
                    assert_eq!(field_bool(&ev, "single_reply"), Some(false));
                    assert_eq!(field_i64(&ev, "hops"), Some(1));
                    assert_eq!(field_str(&ev, "payload"), Some(marker_stream_open));
                    in_id = field_i64(&ev, "in_id");
                }
                Some("inbound_send") if field_i64(&ev, "in_id") == in_id => {
                    got_send = field_str(&ev, "payload").map(str::to_owned);
                }
                Some("inbound_done") if field_i64(&ev, "in_id") == in_id => {
                    got_in_done = true;
                }
                _ => {}
            }
        }
    }
    let in_id = in_id.ok_or_else(|| "server B never observed stream open".to_owned())?;
    assert_eq!(got_send.as_deref(), Some(marker_stream_send));
    assert!(got_in_done, "server B never observed client half-close");

    let mut sent = 0usize;
    let mut saw_backpressure = false;
    let mut received = 0usize;
    let mut got_done = false;
    while !got_done && Instant::now() < stream_deadline {
        if sent < STREAM_EXCEEDING_WINDOW_CHUNKS {
            let idx_byte = u8::try_from(sent).unwrap_or(0);
            let mut chunk = vec![idx_byte; STREAM_CHUNK_BYTES];
            chunk[..STREAM_MARKER_PREFIX.len()].copy_from_slice(STREAM_MARKER_PREFIX);
            chunk[STREAM_MARKER_PREFIX.len()] = idx_byte;
            let Reply::Bool(ok) = mesh_call(
                "mesh:push_item",
                &[Arg::Int(h_b), Arg::Int(in_id), Arg::Bytes(chunk)],
            )?
            else {
                return Err("mesh:push_item did not return Bool".to_owned());
            };
            if ok {
                sent += 1;
                if sent == STREAM_EXCEEDING_WINDOW_CHUNKS {
                    mesh_call("mesh:finish", &[Arg::Int(h_b), Arg::Int(in_id)])?;
                }
                continue;
            }
            saw_backpressure = true;
        }
        for ev in next_events(h_a, 20, 8)? {
            match field_str(&ev, "kind") {
                Some("item") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                    assert_eq!(field_i64(&ev, "hops"), Some(1));
                    let Some(Reply::Bytes(data)) = field(&ev, "data") else {
                        return Err("stream item missing Bytes data".to_owned());
                    };
                    assert_eq!(data.len(), STREAM_CHUNK_BYTES);
                    let want_byte = u8::try_from(received).unwrap_or(0);
                    assert_eq!(&data[..STREAM_MARKER_PREFIX.len()], STREAM_MARKER_PREFIX);
                    assert_eq!(data[STREAM_MARKER_PREFIX.len()], want_byte);
                    assert_eq!(data[STREAM_CHUNK_BYTES - 1], want_byte);
                    received += 1;
                }
                Some("done") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                    assert_eq!(field_i64(&ev, "hops"), Some(1));
                    got_done = true;
                }
                _ => {}
            }
        }
    }
    assert!(
        saw_backpressure,
        "expected credit backpressure exceeding initial 1 MiB stream window"
    );
    assert_eq!(sent, STREAM_EXCEEDING_WINDOW_CHUNKS);
    assert_eq!(received, STREAM_EXCEEDING_WINDOW_CHUNKS);
    assert!(got_done, "client A never received stream terminal done");

    // 6. Cancellation (second stream closed by client A -> inbound_cancel on server B).
    let Reply::Int(cancel_sid) = mesh_call(
        "mesh:open",
        &[Arg::Int(h_a), Arg::Str(route_b_stream.to_owned()), Arg::Nil],
    )?
    else {
        return Err("cancel stream mesh:open did not return Int".to_owned());
    };
    let cancel_deadline = Instant::now() + MESH_CONVERGE_TIMEOUT;
    let mut cancel_in_id: Option<i64> = None;
    while cancel_in_id.is_none() && Instant::now() < cancel_deadline {
        for ev in next_events(h_b, 20, 16)? {
            if field_str(&ev, "kind") == Some("request") {
                cancel_in_id = field_i64(&ev, "in_id");
            }
        }
    }
    let cancel_in_id =
        cancel_in_id.ok_or_else(|| "server B never observed cancel target stream".to_owned())?;
    mesh_call("mesh:close", &[Arg::Int(h_a), Arg::Int(cancel_sid)])?;
    let mut got_cancel = false;
    while !got_cancel && Instant::now() < cancel_deadline {
        for ev in next_events(h_b, 20, 16)? {
            if field_str(&ev, "kind") == Some("inbound_cancel")
                && field_i64(&ev, "in_id") == Some(cancel_in_id)
            {
                got_cancel = true;
            }
        }
    }
    assert!(got_cancel, "server B never observed inbound_cancel");

    for h in [h_a, h_b] {
        let st = mesh_call("mesh:stats", &[Arg::Int(h)])?;
        assert_eq!(field_i64(&st, "active_splices"), Some(0));
    }

    // 7. Clean link drop, node stop, tap evidence verification, and sshd reaping.
    assert_eq!(
        mesh_call(
            "mesh:drop_link",
            &[Arg::Int(h_a), Arg::Int(i64::from(id_b))]
        )?,
        Reply::Bool(true)
    );
    assert_eq!(
        mesh_call(
            "mesh:drop_link",
            &[Arg::Int(h_b), Arg::Int(i64::from(id_a))]
        )?,
        Reply::Bool(true)
    );
    stop_node(h_a)?;
    stop_node(h_b)?;

    let tcp_snap = tcp_tap.stop();
    let unix_snap = unix_tap.stop();
    let sec = fixture.wait_for_security_evidence(1, MESH_CONVERGE_TIMEOUT)?;

    assert_eq!(tcp_snap.accepted_connections, 1);
    assert_eq!(unix_snap.accepted_connections, 1);
    assert_eq!(tcp_snap.client_banners_ok, 1);
    assert_eq!(tcp_snap.server_banners_ok, 1);
    assert_eq!(tcp_snap.forbidden_marker_hits, 0);
    assert!(!sec.kex_algorithms.is_empty());
    assert!(!sec.client_to_server_ciphers.is_empty());
    assert!(!sec.server_to_client_ciphers.is_empty());
    assert!(!sec.client_to_server_ciphers.iter().any(|c| c == "none"));
    assert!(!sec.server_to_client_ciphers.iter().any(|c| c == "none"));
    assert_eq!(sec.accepted_publickey_count, 1);

    assert_eq!(unix_snap.a_to_b.parse_errors, 0);
    assert_eq!(unix_snap.b_to_a.parse_errors, 0);
    assert_eq!(unix_snap.a_to_b.trailing_partial_bytes, 0);
    assert_eq!(unix_snap.b_to_a.trailing_partial_bytes, 0);
    assert!(unix_snap.a_to_b.hello >= 1 && unix_snap.b_to_a.hello >= 1);
    assert!(unix_snap.a_to_b.dbd >= 1 && unix_snap.b_to_a.dbd >= 1);
    assert!(unix_snap.a_to_b.lsa >= 1 && unix_snap.b_to_a.lsa >= 1);
    assert!(unix_snap.a_to_b.open >= 3 && unix_snap.a_to_b.open_end_stream >= 1);
    assert!(unix_snap.b_to_a.open >= 1 && unix_snap.b_to_a.open_end_stream >= 1);
    assert!(unix_snap.a_to_b.send >= 1 && unix_snap.a_to_b.done >= 1);
    assert!(unix_snap.a_to_b.item_end_stream >= 1);
    assert!(
        unix_snap.b_to_a.item >= STREAM_EXCEEDING_WINDOW_CHUNKS + 1
            && unix_snap.b_to_a.item_end_stream >= 1
            && unix_snap.b_to_a.done >= 1
    );
    assert!(unix_snap.a_to_b.window_update >= 1);
    assert!(unix_snap.a_to_b.cancel >= 1);
    assert!(unix_snap.a_to_b_bytes > 0);
    assert!(unix_snap.b_to_a_bytes > 2 * 1024 * 1024);
    assert!(tcp_snap.client_to_server_bytes >= unix_snap.a_to_b_bytes);
    assert!(tcp_snap.server_to_client_bytes >= unix_snap.b_to_a_bytes);

    eprintln!(
        "[mesh_ssh receipt id=({id_a},{id_b})] tcp_conns={} unix_conns={} kex={:?} c2s_cipher={:?} s2c_cipher={:?} pubkey_auth={} tcp_c2s_bytes={} fch1_a2b_bytes={} tcp_s2c_bytes={} fch1_b2a_bytes={} a2b(hello={},dbd={},lsa={},open={},send={},done={},wu={},cancel={}) b2a(hello={},dbd={},lsa={},open={},item={},done={}) markers_leaked={}",
        tcp_snap.accepted_connections,
        unix_snap.accepted_connections,
        sec.kex_algorithms,
        sec.client_to_server_ciphers,
        sec.server_to_client_ciphers,
        sec.accepted_publickey_count,
        tcp_snap.client_to_server_bytes,
        unix_snap.a_to_b_bytes,
        tcp_snap.server_to_client_bytes,
        unix_snap.b_to_a_bytes,
        unix_snap.a_to_b.hello,
        unix_snap.a_to_b.dbd,
        unix_snap.a_to_b.lsa,
        unix_snap.a_to_b.open,
        unix_snap.a_to_b.send,
        unix_snap.a_to_b.done,
        unix_snap.a_to_b.window_update,
        unix_snap.a_to_b.cancel,
        unix_snap.b_to_a.hello,
        unix_snap.b_to_a.dbd,
        unix_snap.b_to_a.lsa,
        unix_snap.b_to_a.open,
        unix_snap.b_to_a.item,
        unix_snap.b_to_a.done,
        tcp_snap.forbidden_marker_hits,
    );

    assert_reaped_fixture(fixture)
}

/// Exercise mixed-link multi-hop relaying (`A --(SSH)--> B <--(non-SSH Unix)--> C`),
/// A–B withdrawal propagation, and independent B–C continuation.
///
/// # Errors
///
/// Returns an error if any setup, relay traffic, withdrawal, B–C independence, or teardown fails.
pub fn drive_mixed_link_relay() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let na_sock = builder.socket_path("na.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;
    let nc_sock = builder.socket_path("nc.sock")?;

    let key_a = builder.enroll_key("client_a", &tap_sock)?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;

    let route_a_echo = "@mix/a:echo";
    let route_b_direct = "@mix/b:direct";
    let route_c_echo = "@mix/c:echo";
    let route_c_stream = "@mix/c:stream";
    let marker_a2c_rpc = "FCH1_MIXED_MARKER_A2C_RPC_01";
    let marker_c2a_rpc = "FCH1_MIXED_MARKER_C2A_RPC_02";
    let marker_a2c_stream = "FCH1_MIXED_MARKER_A2C_STREAM_03";

    let forbidden_markers = vec![
        b"FCH1".to_vec(),
        route_a_echo.as_bytes().to_vec(),
        route_c_echo.as_bytes().to_vec(),
        route_c_stream.as_bytes().to_vec(),
        marker_a2c_rpc.as_bytes().to_vec(),
        marker_c2a_rpc.as_bytes().to_vec(),
        marker_a2c_stream.as_bytes().to_vec(),
    ];
    let tcp_tap = TcpSshTap::start(fixture.port(), forbidden_markers)?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_known_hosts")?;

    let id_a = 1u16;
    let id_b = 2u16;
    let id_c = 3u16;
    let h_a = start_unix_node(id_a, &na_sock, &[route_a_echo])?;
    let h_b = start_unix_node(id_b, &nb_sock, &[])?;
    let h_c = start_unix_node(id_c, &nc_sock, &[route_c_echo, route_c_stream])?;

    let nb_str = nb_sock
        .to_str()
        .ok_or_else(|| "nb_sock is not valid UTF-8".to_owned())?
        .to_owned();
    let nc_str = nc_sock
        .to_str()
        .ok_or_else(|| "nc_sock is not valid UTF-8".to_owned())?
        .to_owned();
    let b_ing_str = b_ing_sock
        .to_str()
        .ok_or_else(|| "b_ing_sock is not valid UTF-8".to_owned())?
        .to_owned();

    // Non-SSH Unix link between B (2) and C (3).
    assert_eq!(
        mesh_call(
            "mesh:add_link",
            &[Arg::Int(h_b), Arg::Int(i64::from(id_c)), Arg::Str(nc_str)],
        )?,
        Reply::Bool(true)
    );
    assert_eq!(
        mesh_call(
            "mesh:add_link",
            &[Arg::Int(h_c), Arg::Int(i64::from(id_b)), Arg::Str(nb_str)],
        )?,
        Reply::Bool(true)
    );

    // SSH link between A (1) and B (2).
    assert_eq!(
        mesh_call(
            "mesh:accept_link_ssh",
            &[
                Arg::Int(h_b),
                Arg::Int(i64::from(id_a)),
                Arg::Str(b_ing_str),
            ],
        )?,
        Reply::Bool(true)
    );
    let ssh_cfg = ssh_config_arg(fixture.login(), &key_a.private_key, &proxy_kh)?;
    assert_eq!(
        mesh_call(
            "mesh:add_link_ssh",
            &[
                Arg::Int(h_a),
                Arg::Int(i64::from(id_b)),
                Arg::Str(tcp_tap.endpoint()),
                ssh_cfg,
            ],
        )?,
        Reply::Bool(true)
    );

    // Multi-hop convergence across mixed transports (SSH + Unix).
    wait_route(h_a, route_c_echo, 2, id_b, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_c, route_a_echo, 2, id_b, MESH_CONVERGE_TIMEOUT)?;

    // Bidirectional 2-hop RPCs A -> C and C -> A through B.
    run_roundtrip_rpc(
        h_a,
        h_c,
        301,
        route_c_echo,
        Arg::Str(marker_a2c_rpc.to_owned()),
        2,
        MESH_CONVERGE_TIMEOUT,
    )?;
    run_roundtrip_rpc(
        h_c,
        h_a,
        302,
        route_a_echo,
        Arg::Str(marker_c2a_rpc.to_owned()),
        2,
        MESH_CONVERGE_TIMEOUT,
    )?;

    // 2-hop stream A -> C through B.
    let Reply::Int(stream_id) = mesh_call(
        "mesh:open",
        &[
            Arg::Int(h_a),
            Arg::Str(route_c_stream.to_owned()),
            Arg::Str(marker_a2c_stream.to_owned()),
        ],
    )?
    else {
        return Err("mixed relay mesh:open did not return Int".to_owned());
    };
    mesh_call(
        "mesh:send",
        &[
            Arg::Int(h_a),
            Arg::Int(stream_id),
            Arg::Str("mix-send-1".to_owned()),
        ],
    )?;
    mesh_call("mesh:finish_send", &[Arg::Int(h_a), Arg::Int(stream_id)])?;

    let relay_deadline = Instant::now() + MESH_CONVERGE_TIMEOUT;
    let mut in_id: Option<i64> = None;
    let mut got_in_done = false;
    while !got_in_done && Instant::now() < relay_deadline {
        for ev in next_events(h_c, 20, 16)? {
            match field_str(&ev, "kind") {
                Some("request") if field_str(&ev, "route") == Some(route_c_stream) => {
                    assert_eq!(field_i64(&ev, "hops"), Some(2));
                    assert_eq!(field_str(&ev, "payload"), Some(marker_a2c_stream));
                    in_id = field_i64(&ev, "in_id");
                }
                Some("inbound_done") if field_i64(&ev, "in_id") == in_id => {
                    got_in_done = true;
                }
                _ => {}
            }
        }
    }
    let in_id = in_id.ok_or_else(|| "node C never saw 2-hop stream open".to_owned())?;
    assert!(got_in_done, "node C never saw 2-hop stream half-close");

    for idx in 0..4usize {
        assert_eq!(
            mesh_call(
                "mesh:push_item",
                &[
                    Arg::Int(h_c),
                    Arg::Int(in_id),
                    Arg::Str(format!("mix-item-{idx}")),
                ],
            )?,
            Reply::Bool(true)
        );
    }
    mesh_call("mesh:finish", &[Arg::Int(h_c), Arg::Int(in_id)])?;

    let mut items = Vec::new();
    let mut got_done = false;
    while !got_done && Instant::now() < relay_deadline {
        for ev in next_events(h_a, 20, 16)? {
            match field_str(&ev, "kind") {
                Some("item") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                    assert_eq!(field_i64(&ev, "hops"), Some(2));
                    if let Some(s) = field_str(&ev, "data") {
                        items.push(s.to_owned());
                    }
                }
                Some("done") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                    assert_eq!(field_i64(&ev, "hops"), Some(2));
                    got_done = true;
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        items,
        vec!["mix-item-0", "mix-item-1", "mix-item-2", "mix-item-3"]
    );
    assert!(got_done, "node A never saw 2-hop stream done");

    let stats_b = mesh_call("mesh:stats", &[Arg::Int(h_b)])?;
    let transit_forwarded = field_i64(&stats_b, "transit_forwarded").unwrap_or(0);
    assert!(transit_forwarded > 0);
    assert_eq!(field_i64(&stats_b, "local_served"), Some(0));
    assert_eq!(field_i64(&stats_b, "active_splices"), Some(0));

    // Drop A-B SSH link: A withdraws B/C routes, C withdraws A route, B-C stays independent.
    assert_eq!(
        mesh_call(
            "mesh:drop_link",
            &[Arg::Int(h_a), Arg::Int(i64::from(id_b))]
        )?,
        Reply::Bool(true)
    );
    assert_eq!(
        mesh_call(
            "mesh:drop_link",
            &[Arg::Int(h_b), Arg::Int(i64::from(id_a))]
        )?,
        Reply::Bool(true)
    );
    wait_route_absent(h_a, route_c_echo, MESH_CONVERGE_TIMEOUT)?;
    wait_route_absent(h_c, route_a_echo, MESH_CONVERGE_TIMEOUT)?;

    // B <-> C continues serving direct RPCs independently without disruption.
    assert_eq!(
        mesh_call(
            "mesh:add_route",
            &[Arg::Int(h_b), Arg::Str(route_b_direct.to_owned())],
        )?,
        Reply::Bool(true)
    );
    wait_route(h_c, route_b_direct, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    run_roundtrip_rpc(
        h_c,
        h_b,
        401,
        route_b_direct,
        Arg::Str("bc-direct-c2b".to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;
    run_roundtrip_rpc(
        h_b,
        h_c,
        402,
        route_c_echo,
        Arg::Str("bc-direct-b2c".to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;

    stop_node(h_a)?;
    stop_node(h_b)?;
    stop_node(h_c)?;

    let tcp_snap = tcp_tap.stop();
    let unix_snap = unix_tap.stop();
    let sec = fixture.wait_for_security_evidence(1, MESH_CONVERGE_TIMEOUT)?;

    assert_eq!(tcp_snap.accepted_connections, 1);
    assert_eq!(unix_snap.accepted_connections, 1);
    assert_eq!(tcp_snap.client_banners_ok, 1);
    assert_eq!(tcp_snap.server_banners_ok, 1);
    assert_eq!(tcp_snap.forbidden_marker_hits, 0);
    assert!(!sec.kex_algorithms.is_empty());
    assert!(!sec.client_to_server_ciphers.is_empty());
    assert!(!sec.server_to_client_ciphers.is_empty());
    assert!(!sec.client_to_server_ciphers.iter().any(|c| c == "none"));
    assert!(!sec.server_to_client_ciphers.iter().any(|c| c == "none"));
    assert_eq!(sec.accepted_publickey_count, 1);

    assert_eq!(unix_snap.a_to_b.parse_errors, 0);
    assert_eq!(unix_snap.b_to_a.parse_errors, 0);
    assert_eq!(unix_snap.a_to_b.trailing_partial_bytes, 0);
    assert_eq!(unix_snap.b_to_a.trailing_partial_bytes, 0);
    assert!(unix_snap.a_to_b.hello >= 1 && unix_snap.b_to_a.hello >= 1);
    assert!(unix_snap.a_to_b.dbd >= 1 && unix_snap.b_to_a.dbd >= 1);
    assert!(unix_snap.a_to_b.lsa >= 1 && unix_snap.b_to_a.lsa >= 1);
    assert!(unix_snap.a_to_b.open >= 2 && unix_snap.b_to_a.open >= 1);
    assert!(unix_snap.a_to_b.send >= 1 && unix_snap.a_to_b.done >= 1);
    assert!(unix_snap.b_to_a.item >= 5 && unix_snap.b_to_a.done >= 1);
    assert!(tcp_snap.client_to_server_bytes >= unix_snap.a_to_b_bytes);
    assert!(tcp_snap.server_to_client_bytes >= unix_snap.b_to_a_bytes);

    eprintln!(
        "[mesh_ssh mixed-relay receipt] tcp_conns={} unix_conns={} kex={:?} c2s_cipher={:?} s2c_cipher={:?} pubkey_auth={} transit_forwarded={} tcp_c2s_bytes={} fch1_a2b_bytes={} tcp_s2c_bytes={} fch1_b2a_bytes={} markers_leaked={}",
        tcp_snap.accepted_connections,
        unix_snap.accepted_connections,
        sec.kex_algorithms,
        sec.client_to_server_ciphers,
        sec.server_to_client_ciphers,
        sec.accepted_publickey_count,
        transit_forwarded,
        tcp_snap.client_to_server_bytes,
        unix_snap.a_to_b_bytes,
        tcp_snap.server_to_client_bytes,
        unix_snap.b_to_a_bytes,
        tcp_snap.forbidden_marker_hits,
    );

    assert_reaped_fixture(fixture)
}
