//! Lifecycle recovery integration scenarios (child kill during stream, drop during setup, stop under load).

use super::nodes::{
    MeshSuiteGuard, accept_link_ssh, add_link_ssh, drop_link, field_i64, field_str, mesh_call,
    next_events, run_roundtrip_rpc, start_unix_node, stats_i64, stop_node, wait_route,
    wait_route_absent,
};
use super::process::{find_owned_ssh_child_pids, kill_pid_sigkill, wait_pid_reaped};
use super::security::{
    assert_reaped_fixture, start_control_pair, verify_control_rpc, wait_until,
    write_dummy_known_hosts,
};
use super::tap::{StalledTcpListener, TcpSshTap, UnixFch1Tap};
use super::{ClientKey, PrivateDir, SshFixtureBuilder};
use faber_leaf_net::{Arg, Reply};
use std::thread;
use std::time::{Duration, Instant};

const MESH_CONVERGE_TIMEOUT: Duration = Duration::from_secs(10);

/// Kill live `/usr/bin/ssh` child during an active mid-flight stream, verify single terminal error,
/// uninterrupted control link, automatic SSH recovery, zero stream replay, and healthy follow-up RPC/stream.
///
/// # Errors
///
/// Returns an error if terminal events duplicate, control RPC fails, recovery stalls, or replay occurs.
pub fn drive_kill_during_stream_recovers_without_replay() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;

    let key_a = builder.enroll_key("client_a", &tap_sock)?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;
    let tcp_tap = TcpSshTap::start(fixture.port(), Vec::new())?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_kh")?;

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_b_rpc, route_b_stream, route_d) =
        ("@rec/a:ctrl", "@rec/b:rpc", "@rec/b:stream", "@rec/d:ctrl");

    let (h_a, h_d) = start_control_pair(fixture.dir(), id_a, id_d, route_a, route_d)?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b_rpc, route_b_stream])?;
    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_a.private_key,
        &proxy_kh,
    )?);

    wait_route(h_a, route_b_stream, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_b, route_a, 1, id_a, MESH_CONVERGE_TIMEOUT)?;

    let Reply::Int(stream_id) = mesh_call(
        "mesh:open",
        &[
            Arg::Int(h_a),
            Arg::Str(route_b_stream.to_owned()),
            Arg::Str("mid-flight-open".to_owned()),
        ],
    )?
    else {
        return Err("mesh:open did not return Int".to_owned());
    };
    mesh_call(
        "mesh:send",
        &[
            Arg::Int(h_a),
            Arg::Int(stream_id),
            Arg::Str("mid-flight-send".to_owned()),
        ],
    )?;

    let mut stream_open_count = 0usize;
    let mut in_id: Option<i64> = None;
    let mut got_send = false;
    let deadline = Instant::now() + MESH_CONVERGE_TIMEOUT;
    while (!got_send || in_id.is_none()) && Instant::now() < deadline {
        for ev in next_events(h_b, 20, 16)? {
            match field_str(&ev, "kind") {
                Some("request") if field_str(&ev, "route") == Some(route_b_stream) => {
                    stream_open_count += 1;
                    in_id = field_i64(&ev, "in_id");
                }
                Some("inbound_send") if field_i64(&ev, "in_id") == in_id => {
                    got_send = true;
                }
                _ => {}
            }
        }
    }
    assert_eq!(stream_open_count, 1);
    let in_id = in_id.ok_or_else(|| "B never observed stream open".to_owned())?;
    assert!(got_send, "B never observed initial stream send");

    assert_eq!(
        mesh_call(
            "mesh:push_item",
            &[
                Arg::Int(h_b),
                Arg::Int(in_id),
                Arg::Str("item-before-kill".to_owned()),
            ],
        )?,
        Reply::Bool(true)
    );
    let mut got_first_item = false;
    while !got_first_item && Instant::now() < deadline {
        for ev in next_events(h_a, 20, 16)? {
            if field_str(&ev, "kind") == Some("item")
                && field_i64(&ev, "stream_id") == Some(stream_id)
                && field_str(&ev, "data") == Some("item-before-kill")
            {
                got_first_item = true;
            }
        }
    }
    assert!(got_first_item, "A never received pre-kill item");

    // Kill the exact /usr/bin/ssh child PID owned by this test and fixture.
    let ssh_pids = find_owned_ssh_child_pids(&proxy_kh)?;
    assert_eq!(
        ssh_pids.len(),
        1,
        "expected exactly one owned ssh child, got {ssh_pids:?}"
    );
    kill_pid_sigkill(ssh_pids[0])?;

    let mut stream_errors = 0usize;
    let err_deadline = Instant::now() + MESH_CONVERGE_TIMEOUT;
    while stream_errors == 0 && Instant::now() < err_deadline {
        for ev in next_events(h_a, 20, 16)? {
            if field_str(&ev, "kind") == Some("error")
                && field_i64(&ev, "stream_id") == Some(stream_id)
                && field_str(&ev, "error") == Some("peer_disconnected")
            {
                stream_errors += 1;
            }
        }
    }
    assert_eq!(stream_errors, 1);
    verify_control_rpc(h_a, h_d, 70, route_d, "ctrl-during-ssh-kill")?;

    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || {
            tcp_tap.snapshot().accepted_connections >= 2
                && unix_tap.snapshot().accepted_connections >= 2
        },
        "automatic SSH reconnect after child SIGKILL",
    )?;
    let _sec = fixture.wait_for_security_evidence(2, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_a, route_b_stream, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_b, route_a, 1, id_a, MESH_CONVERGE_TIMEOUT)?;

    thread::sleep(Duration::from_millis(120));
    for ev in next_events(h_a, 15, 32)? {
        if field_i64(&ev, "stream_id") == Some(stream_id) {
            return Err(format!(
                "unexpected duplicate event for killed stream_id {stream_id}: {ev:?}"
            ));
        }
    }
    for ev in next_events(h_b, 15, 32)? {
        if field_str(&ev, "kind") == Some("request")
            && field_str(&ev, "route") == Some(route_b_stream)
        {
            stream_open_count += 1;
        }
    }
    assert_eq!(
        stream_open_count, 1,
        "aborted stream must never replay after reconnect"
    );

    run_roundtrip_rpc(
        h_a,
        h_b,
        71,
        route_b_rpc,
        Arg::Str("post-recovery-a2b".to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;
    run_roundtrip_rpc(
        h_b,
        h_a,
        72,
        route_a,
        Arg::Str("post-recovery-b2a".to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;

    let Reply::Int(sid2) = mesh_call(
        "mesh:open",
        &[
            Arg::Int(h_a),
            Arg::Str(route_b_stream.to_owned()),
            Arg::Str("post-recovery-stream".to_owned()),
        ],
    )?
    else {
        return Err("post-recovery mesh:open did not return Int".to_owned());
    };
    mesh_call("mesh:finish_send", &[Arg::Int(h_a), Arg::Int(sid2)])?;
    let mut in_id_2: Option<i64> = None;
    let post_deadline = Instant::now() + MESH_CONVERGE_TIMEOUT;
    while in_id_2.is_none() && Instant::now() < post_deadline {
        for ev in next_events(h_b, 20, 16)? {
            if field_str(&ev, "kind") == Some("request")
                && field_str(&ev, "route") == Some(route_b_stream)
            {
                in_id_2 = field_i64(&ev, "in_id");
            }
        }
    }
    let in_id_2 = in_id_2.ok_or_else(|| "B never observed post-recovery stream".to_owned())?;
    assert_eq!(
        mesh_call(
            "mesh:push_item",
            &[
                Arg::Int(h_b),
                Arg::Int(in_id_2),
                Arg::Str("post-item".to_owned()),
            ],
        )?,
        Reply::Bool(true)
    );
    mesh_call("mesh:finish", &[Arg::Int(h_b), Arg::Int(in_id_2)])?;

    let mut got_post_item = false;
    let mut got_post_done = false;
    while !got_post_done && Instant::now() < post_deadline {
        for ev in next_events(h_a, 20, 16)? {
            match field_str(&ev, "kind") {
                Some("item") if field_i64(&ev, "stream_id") == Some(sid2) => {
                    got_post_item = field_str(&ev, "data") == Some("post-item");
                }
                Some("done") if field_i64(&ev, "stream_id") == Some(sid2) => {
                    got_post_done = true;
                }
                _ => {}
            }
        }
    }
    assert!(got_post_item && got_post_done);
    verify_control_rpc(h_a, h_d, 73, route_d, "ctrl-after-recovery")?;

    stop_node(h_a)?;
    stop_node(h_b)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _unix_snap = unix_tap.stop();
    assert_reaped_fixture(fixture)
}

/// Drop an SSH link while `/usr/bin/ssh` is stalled in setup/handshake; verify idempotent drop,
/// healthy control link, and immediate reaping (`ESRCH`) of the spawned `/usr/bin/ssh` child.
///
/// # Errors
///
/// Returns an error if drop fails, control link degrades, or the SSH child leaks.
pub fn drive_drop_during_setup_reaps_child() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let dir = PrivateDir::new("fmsh-drop")?;
    let stalled = StalledTcpListener::start()?;
    let kh_path = write_dummy_known_hosts(dir.path(), 22, "stalled_kh")?;
    let id_path = write_dummy_known_hosts(dir.path(), 22, "stalled_id")?;
    let dummy_key = ClientKey {
        private_key: id_path,
        public_key_line: String::new(),
    };

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_d) = ("@drop/a:ctrl", "@drop/d:ctrl");
    let (h_a, h_d) = start_control_pair(dir.path(), id_a, id_d, route_a, route_d)?;

    assert!(add_link_ssh(
        h_a,
        id_b,
        &stalled.endpoint(),
        "mesh_peer",
        &dummy_key.private_key,
        &kh_path,
    )?);

    let mut ssh_pids = Vec::new();
    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || {
            if stalled.accepted_count() < 1 {
                return false;
            }
            if let Ok(pids) = find_owned_ssh_child_pids(&kh_path) {
                ssh_pids = pids;
                !ssh_pids.is_empty()
            } else {
                false
            }
        },
        "stalled TCP accept and live ssh child PID",
    )?;
    verify_control_rpc(h_a, h_d, 80, route_d, "ctrl-during-stalled-setup")?;

    assert!(drop_link(h_a, id_b)?);
    assert!(!drop_link(h_a, id_b)?);

    for pid in &ssh_pids {
        wait_pid_reaped(*pid, Duration::from_secs(3))?;
    }
    assert!(find_owned_ssh_child_pids(&kh_path)?.is_empty());
    verify_control_rpc(h_a, h_d, 81, route_d, "ctrl-after-drop-during-setup")?;

    stop_node(h_a)?;
    stop_node(h_d)?;
    stalled.stop();
    Ok(())
}

/// Call `mesh:stop_node` on node A under active bidirectional stream + RPC traffic over SSH;
/// verify prompt stop, single `shutdown` terminal event, `active_splices == 0` on B, and full
/// child/fixture cleanup (`ESRCH`).
///
/// # Errors
///
/// Returns an error if shutdown stalls, events duplicate, splices leak, or processes remain alive.
pub fn drive_stop_under_load_tears_down_cleanly() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;

    let key_a = builder.enroll_key("client_a", &tap_sock)?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;
    let tcp_tap = TcpSshTap::start(fixture.port(), Vec::new())?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_kh")?;

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_b_rpc, route_b_stream, route_d) = (
        "@load/a:ctrl",
        "@load/b:rpc",
        "@load/b:stream",
        "@load/d:ctrl",
    );

    let (h_a, h_d) = start_control_pair(fixture.dir(), id_a, id_d, route_a, route_d)?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b_rpc, route_b_stream])?;
    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_a.private_key,
        &proxy_kh,
    )?);

    wait_route(h_a, route_b_stream, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_b, route_a, 1, id_a, MESH_CONVERGE_TIMEOUT)?;
    let ssh_pids = find_owned_ssh_child_pids(&proxy_kh)?;
    assert_eq!(ssh_pids.len(), 1);

    let Reply::Int(stream_id) = mesh_call(
        "mesh:open",
        &[
            Arg::Int(h_a),
            Arg::Str(route_b_stream.to_owned()),
            Arg::Str("load-stream".to_owned()),
        ],
    )?
    else {
        return Err("mesh:open did not return Int".to_owned());
    };
    mesh_call(
        "mesh:send",
        &[
            Arg::Int(h_a),
            Arg::Int(stream_id),
            Arg::Str("load-send".to_owned()),
        ],
    )?;
    mesh_call(
        "mesh:call_async",
        &[
            Arg::Int(h_a),
            Arg::Int(901),
            Arg::Str(route_b_rpc.to_owned()),
            Arg::Str("load-rpc".to_owned()),
        ],
    )?;

    let deadline = Instant::now() + MESH_CONVERGE_TIMEOUT;
    let mut stream_in_id: Option<i64> = None;
    let mut rpc_seen = false;
    while (stream_in_id.is_none() || !rpc_seen) && Instant::now() < deadline {
        for ev in next_events(h_b, 20, 16)? {
            if field_str(&ev, "kind") == Some("request") {
                if field_str(&ev, "route") == Some(route_b_stream) {
                    stream_in_id = field_i64(&ev, "in_id");
                } else if field_str(&ev, "route") == Some(route_b_rpc) {
                    rpc_seen = true;
                }
            }
        }
    }
    let stream_in_id =
        stream_in_id.ok_or_else(|| "B never observed load stream request".to_owned())?;
    assert!(rpc_seen, "B never observed load RPC request");
    assert_eq!(
        mesh_call(
            "mesh:push_item",
            &[
                Arg::Int(h_b),
                Arg::Int(stream_in_id),
                Arg::Str("load-item".to_owned()),
            ],
        )?,
        Reply::Bool(true)
    );

    let mut got_load_item = false;
    while !got_load_item && Instant::now() < deadline {
        for ev in next_events(h_a, 20, 16)? {
            if field_str(&ev, "kind") == Some("item")
                && field_i64(&ev, "stream_id") == Some(stream_id)
                && field_str(&ev, "data") == Some("load-item")
            {
                got_load_item = true;
            }
        }
    }
    assert!(got_load_item, "A never observed active load stream item");

    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let waiter = thread::spawn(move || -> Result<Vec<Reply>, String> {
        ready_tx
            .send(())
            .map_err(|err| format!("waiter failed signaling readiness: {err}"))?;
        match mesh_call(
            "mesh:next_events",
            &[Arg::Int(h_a), Arg::Int(3000), Arg::Int(64), Arg::Bool(true)],
        )? {
            Reply::List(evs) => Ok(evs),
            other => Err(format!("mesh:next_events returned non-list: {other:?}")),
        }
    });
    ready_rx
        .recv_timeout(Duration::from_secs(2))
        .map_err(|err| format!("waiter thread failed to start: {err}"))?;
    thread::sleep(Duration::from_millis(40));

    let stop_started = Instant::now();
    stop_node(h_a)?;
    if stop_started.elapsed() >= Duration::from_secs(5) {
        return Err(format!(
            "stop_node under load took too long: {}ms",
            stop_started.elapsed().as_millis()
        ));
    }

    let waiter_evs = waiter
        .join()
        .map_err(|_| "shutdown event waiter thread panicked".to_owned())??;
    let shutdown_count = waiter_evs
        .iter()
        .filter(|ev| field_str(ev, "kind") == Some("shutdown"))
        .count();
    assert_eq!(
        shutdown_count, 1,
        "expected exactly one shutdown event on stop_node, got {waiter_evs:?}"
    );

    wait_route_absent(h_b, route_a, MESH_CONVERGE_TIMEOUT)?;
    assert_eq!(stats_i64(h_b, "active_splices")?, 0);

    for pid in &ssh_pids {
        wait_pid_reaped(*pid, Duration::from_secs(3))?;
    }
    assert!(find_owned_ssh_child_pids(&proxy_kh)?.is_empty());

    stop_node(h_b)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _unix_snap = unix_tap.stop();
    assert_reaped_fixture(fixture)
}
