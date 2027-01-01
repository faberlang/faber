//! Negative fail-closed OpenSSH security controls for `mesh_ssh`.

use super::nodes::{
    MeshSuiteGuard, accept_link_ssh, add_link_plain, add_link_ssh, assert_route_absent, drop_link,
    link_unix_pair, run_roundtrip_rpc, start_unix_node, start_unix_node_accepting, stats_i64,
    stop_node, wait_route, wait_route_absent,
};
use super::process::assert_pid_reaped;
use super::tap::{StalledTcpListener, TcpSshTap, UnixFch1Tap};
use super::{ClientKey, SshFixtureBuilder, SshLoopbackFixture};
use faber_leaf_net::Arg;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

const MESH_CONVERGE_TIMEOUT: Duration = Duration::from_secs(10);
const SETTLE_TIMEOUT: Duration = Duration::from_millis(450);

pub(super) fn assert_reaped_fixture(fixture: SshLoopbackFixture) -> Result<(), String> {
    let fixture_dir = fixture.dir().to_path_buf();
    let sshd_pid = fixture
        .sshd_pid()
        .ok_or_else(|| "expected live sshd PID".to_owned())?;
    drop(fixture);
    assert_pid_reaped(sshd_pid)?;
    if fixture_dir.exists() {
        return Err(format!(
            "expected fixture directory {} to be removed on drop",
            fixture_dir.display()
        ));
    }
    Ok(())
}

pub(super) fn wait_until<F: FnMut() -> bool>(
    timeout: Duration,
    mut pred: F,
    desc: &str,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(15));
    }
    if pred() {
        Ok(())
    } else {
        Err(format!("timed out waiting for {desc}"))
    }
}

pub(super) fn start_control_pair(
    dir: &Path,
    id_a: u16,
    id_d: u16,
    route_a: &str,
    route_d: &str,
) -> Result<(i64, i64), String> {
    let na_sock = dir.join("na.sock");
    let nd_sock = dir.join("nd.sock");
    let h_a = start_unix_node(id_a, &na_sock, &[route_a])?;
    let h_d = start_unix_node(id_d, &nd_sock, &[route_d])?;
    link_unix_pair(h_a, id_a, &na_sock, h_d, id_d, &nd_sock)?;
    wait_route(h_a, route_d, 1, id_d, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_d, route_a, 1, id_a, MESH_CONVERGE_TIMEOUT)?;
    Ok((h_a, h_d))
}

pub(super) fn verify_control_rpc(
    h_a: i64,
    h_d: i64,
    req_id: i64,
    route_d: &str,
    payload: &str,
) -> Result<(), String> {
    run_roundtrip_rpc(
        h_a,
        h_d,
        req_id,
        route_d,
        Arg::Str(payload.to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )
}

pub(super) fn write_dummy_known_hosts(
    dir: &Path,
    port: u16,
    name: &str,
) -> Result<PathBuf, String> {
    let path = dir.join(name);
    let line = format!(
        "[127.0.0.1]:{port} ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKnownHostsTestKey00000000000000000000\n"
    );
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&path)
        .map_err(|err| format!("failed creating {}: {err}", path.display()))?;
    file.write_all(line.as_bytes())
        .map_err(|err| format!("failed writing {}: {err}", path.display()))?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))
        .map_err(|err| format!("failed setting 0600 on {}: {err}", path.display()))?;
    Ok(path)
}

fn assert_ssh_pin_preserved(
    h_a: i64,
    id_b: u16,
    nb_sock: &Path,
    endpoint: &str,
    login: &str,
    key: &ClientKey,
    known_hosts: &Path,
) -> Result<(), String> {
    if add_link_plain(h_a, id_b, nb_sock).is_ok() {
        return Err(format!(
            "ordinary mesh:add_link to SSH-pinned peer {id_b} unexpectedly succeeded"
        ));
    }
    if add_link_ssh(h_a, id_b, endpoint, login, &key.private_key, known_hosts)? {
        return Err("expected repeated add_link_ssh to return false when pin preserved".to_owned());
    }
    Ok(())
}

/// Negative control: unknown host key fails closed, preserves SSH pin, and keeps control link healthy.
///
/// # Errors
///
/// Returns an error if host verification leaks to ingress, routes appear, pin breaks, or cleanup fails.
pub fn drive_unknown_host_key_fails_closed() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;

    let key_a = builder.enroll_key("client_a", &tap_sock)?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;

    let tcp_tap = TcpSshTap::start(fixture.port(), Vec::new())?;
    let wrong_kh =
        fixture.write_wrong_known_hosts_for_port(tcp_tap.proxy_port(), "wrong_proxy_kh")?;

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_b, route_d) = ("@neg/a:ctrl", "@neg/b:svc", "@neg/d:ctrl");
    let (h_a, h_d) = start_control_pair(fixture.dir(), id_a, id_d, route_a, route_d)?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b])?;
    verify_control_rpc(h_a, h_d, 10, route_d, "ctrl-before-unknown-host")?;

    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_a.private_key,
        &wrong_kh,
    )?);

    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || tcp_tap.snapshot().accepted_connections >= 2,
        "ssh reconnect attempt after unknown host key failure",
    )?;
    thread::sleep(SETTLE_TIMEOUT);

    assert_eq!(unix_tap.snapshot().accepted_connections, 0);
    assert_route_absent(h_a, route_b)?;
    assert_route_absent(h_b, route_a)?;
    assert_ssh_pin_preserved(
        h_a,
        id_b,
        &nb_sock,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_a,
        &wrong_kh,
    )?;
    verify_control_rpc(h_a, h_d, 11, route_d, "ctrl-during-unknown-host")?;

    assert!(drop_link(h_a, id_b)?);
    assert!(drop_link(h_b, id_a)?);
    stop_node(h_a)?;
    stop_node(h_b)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _unix_snap = unix_tap.stop();
    assert_reaped_fixture(fixture)
}

/// Negative control: changed host key on reconnect fails closed, withdraws routes, and keeps control healthy.
///
/// # Errors
///
/// Returns an error if reconnect reaches Fixture 2 ingress, routes return, or cleanup fails.
pub fn drive_changed_host_key_fails_closed() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder2 = SshFixtureBuilder::new()?;
    let tap2_sock = builder2.socket_path("tap2.sock")?;
    let key_a = builder2.enroll_key("client_a", &tap2_sock)?;

    let mut builder1 = SshFixtureBuilder::new()?;
    let tap1_sock = builder1.socket_path("tap1.sock")?;
    builder1.enroll_public_key(key_a.public_key_line.clone(), &tap1_sock)?;

    let b_ing_sock = builder2.socket_path("b_ing.sock")?;
    let nb_sock = builder2.socket_path("nb.sock")?;
    let unix_tap_1 = UnixFch1Tap::start(tap1_sock, b_ing_sock.clone())?;
    let unix_tap_2 = UnixFch1Tap::start(tap2_sock, b_ing_sock.clone())?;

    let fixture2 = builder2.start()?;
    let fixture1 = builder1.start()?;

    let tcp_tap = TcpSshTap::start(fixture1.port(), Vec::new())?;
    let proxy_kh_1 = fixture2.dir().join("proxy_kh_1");
    fixture1.write_known_hosts_into_path(tcp_tap.proxy_port(), &proxy_kh_1, false)?;

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_b, route_d) = ("@chg/a:ctrl", "@chg/b:svc", "@chg/d:ctrl");
    let (h_a, h_d) = start_control_pair(fixture2.dir(), id_a, id_d, route_a, route_d)?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b])?;

    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture1.login(),
        &key_a.private_key,
        &proxy_kh_1,
    )?);

    wait_route(h_a, route_b, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    run_roundtrip_rpc(
        h_a,
        h_b,
        20,
        route_b,
        Arg::Str("before-host-key-change".to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;
    assert_eq!(unix_tap_1.snapshot().accepted_connections, 1);

    tcp_tap.set_target_port(fixture2.port());
    tcp_tap.drop_active_connections();
    assert_reaped_fixture(fixture1)?;

    wait_route_absent(h_a, route_b, MESH_CONVERGE_TIMEOUT)?;
    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || tcp_tap.snapshot().accepted_connections >= 2,
        "reconnect attempt against Fixture 2 after Fixture 1 stop",
    )?;
    thread::sleep(SETTLE_TIMEOUT);

    assert_eq!(unix_tap_2.snapshot().accepted_connections, 0);
    assert_route_absent(h_a, route_b)?;
    verify_control_rpc(h_a, h_d, 21, route_d, "ctrl-after-host-key-change")?;

    assert!(drop_link(h_a, id_b)?);
    assert!(drop_link(h_b, id_a)?);
    stop_node(h_a)?;
    stop_node(h_b)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _u1 = unix_tap_1.stop();
    let _u2 = unix_tap_2.stop();
    assert_reaped_fixture(fixture2)
}

/// Negative control: unenrolled client key fails closed with zero accepted pubkeys and zero plain retry.
///
/// # Errors
///
/// Returns an error if pubkey auth succeeds, ingress accepts, pin breaks, or cleanup fails.
pub fn drive_denied_client_key_fails_closed() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;

    let _enrolled_key = builder.enroll_key("enrolled_a", &tap_sock)?;
    let unauth_key = builder.generate_unenrolled_key("unenrolled_a")?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;

    let tcp_tap = TcpSshTap::start(fixture.port(), Vec::new())?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_kh")?;

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_b, route_d) = ("@denied/a:ctrl", "@denied/b:svc", "@denied/d:ctrl");
    let (h_a, h_d) = start_control_pair(fixture.dir(), id_a, id_d, route_a, route_d)?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b])?;

    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &unauth_key.private_key,
        &proxy_kh,
    )?);

    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || tcp_tap.snapshot().accepted_connections >= 2,
        "ssh retry after denied client key",
    )?;
    thread::sleep(SETTLE_TIMEOUT);

    assert_eq!(fixture.security_evidence().accepted_publickey_count, 0);
    assert_eq!(unix_tap.snapshot().accepted_connections, 0);
    assert_route_absent(h_a, route_b)?;
    assert_route_absent(h_b, route_a)?;
    assert_ssh_pin_preserved(
        h_a,
        id_b,
        &nb_sock,
        &tcp_tap.endpoint(),
        fixture.login(),
        &unauth_key,
        &proxy_kh,
    )?;
    verify_control_rpc(h_a, h_d, 30, route_d, "ctrl-during-denied-key")?;

    assert!(drop_link(h_a, id_b)?);
    assert!(drop_link(h_b, id_a)?);
    stop_node(h_a)?;
    stop_node(h_b)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _unix_snap = unix_tap.stop();
    assert_reaped_fixture(fixture)
}

/// Negative control: absent `Subsystem faber-mesh` (with `restrict` key without `command=`) fails closed.
///
/// # Errors
///
/// Returns an error if subsystem fallback connects, routes appear, pin breaks, or cleanup fails.
pub fn drive_missing_subsystem_fails_closed() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?.without_mesh_subsystem();
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;

    let key_no_cmd = builder.enroll_restricted_key_without_command("no_cmd_a")?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;

    let tcp_tap = TcpSshTap::start(fixture.port(), Vec::new())?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_kh")?;

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_b, route_d) = ("@nosub/a:ctrl", "@nosub/b:svc", "@nosub/d:ctrl");
    let (h_a, h_d) = start_control_pair(fixture.dir(), id_a, id_d, route_a, route_d)?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b])?;

    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_no_cmd.private_key,
        &proxy_kh,
    )?);

    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || {
            tcp_tap.snapshot().accepted_connections >= 2
                && fixture.security_evidence().accepted_publickey_count >= 1
        },
        "pubkey auth + missing-subsystem rejection",
    )?;
    thread::sleep(SETTLE_TIMEOUT);

    assert_eq!(unix_tap.snapshot().accepted_connections, 0);
    assert_route_absent(h_a, route_b)?;
    assert_route_absent(h_b, route_a)?;
    assert_ssh_pin_preserved(
        h_a,
        id_b,
        &nb_sock,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_no_cmd,
        &proxy_kh,
    )?;
    verify_control_rpc(h_a, h_d, 40, route_d, "ctrl-during-missing-subsystem")?;

    assert!(drop_link(h_a, id_b)?);
    assert!(drop_link(h_b, id_a)?);
    stop_node(h_a)?;
    stop_node(h_b)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _unix_snap = unix_tap.stop();
    assert_reaped_fixture(fixture)
}

/// Negative control: wrong peer Hello in either direction (dial expectation vs ingress expectation) fails closed.
///
/// # Errors
///
/// Returns an error if either mismatched identity installs a live link or route.
pub fn drive_wrong_peer_hello_fails_closed() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_x_sock = builder.socket_path("tap_x.sock")?;
    let x_ing_sock = builder.socket_path("x_ing.sock")?;
    let nx_sock = builder.socket_path("nx.sock")?;

    let tap_b_sock = builder.socket_path("tap_b.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;
    let ny_sock = builder.socket_path("ny.sock")?;

    let key_x = builder.enroll_key("key_x", &tap_x_sock)?;
    let key_b = builder.enroll_key("key_b", &tap_b_sock)?;
    let unix_tap_x = UnixFch1Tap::start(tap_x_sock, x_ing_sock.clone())?;
    let unix_tap_b = UnixFch1Tap::start(tap_b_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;

    let tcp_tap = TcpSshTap::start(fixture.port(), Vec::new())?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_kh")?;

    let (id_a, id_b, id_d, id_x, id_y) = (1u16, 2u16, 4u16, 77u16, 99u16);
    let (route_a, route_d, route_x, route_b, route_y) = (
        "@hello/a:ctrl",
        "@hello/d:ctrl",
        "@hello/x:svc",
        "@hello/b:svc",
        "@hello/y:svc",
    );

    let (h_a, h_d) = start_control_pair(fixture.dir(), id_a, id_d, route_a, route_d)?;
    let h_x = start_unix_node(id_x, &nx_sock, &[route_x])?;
    let h_b = start_unix_node(id_b, &nb_sock, &[route_b])?;
    let h_y = start_unix_node(id_y, &ny_sock, &[route_y])?;

    // Case 1: Node A expects id_b=2, but key_x reaches Node X (node_id=77).
    assert!(accept_link_ssh(h_x, id_a, &x_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_x.private_key,
        &proxy_kh,
    )?);

    // Case 2: Node B expects id_a=1 via accept_link_ssh(1, ...), while Node Y (node_id=99) dials key_b.
    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_y,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_b.private_key,
        &proxy_kh,
    )?);

    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || {
            unix_tap_x.snapshot().accepted_connections >= 1
                && unix_tap_b.snapshot().accepted_connections >= 1
                && tcp_tap.snapshot().accepted_connections >= 3
        },
        "both wrong-Hello attempts reaching ingress and failing closed",
    )?;
    thread::sleep(SETTLE_TIMEOUT);

    assert_route_absent(h_a, route_x)?;
    assert_route_absent(h_x, route_a)?;
    assert_route_absent(h_b, route_y)?;
    assert_route_absent(h_y, route_b)?;
    assert_eq!(stats_i64(h_a, "link_count")?, 1);
    assert_eq!(stats_i64(h_x, "link_count")?, 0);
    assert_eq!(stats_i64(h_b, "link_count")?, 0);
    assert_eq!(stats_i64(h_y, "link_count")?, 0);
    verify_control_rpc(h_a, h_d, 50, route_d, "ctrl-during-wrong-hello")?;

    stop_node(h_a)?;
    stop_node(h_x)?;
    stop_node(h_b)?;
    stop_node(h_y)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _ux = unix_tap_x.stop();
    let _ub = unix_tap_b.stop();
    assert_reaped_fixture(fixture)
}

/// Negative control: ordinary inbound claiming SSH-protected peer ID cannot displace live or
/// disconnected SSH peer, and dialer never performs hidden plain retry.
///
/// # Errors
///
/// Returns an error if rogue inbound installs routes, disturbs live SSH, or dialer connects plain.
pub fn drive_protected_peer_blocks_ordinary_inbound_and_plain_retry() -> Result<(), String> {
    let _suite = MeshSuiteGuard::acquire();
    let mut builder = SshFixtureBuilder::new()?;
    let tap_sock = builder.socket_path("tap.sock")?;
    let b_ing_sock = builder.socket_path("b_ing.sock")?;
    let nb_sock = builder.socket_path("nb.sock")?;
    let nr_sock = builder.socket_path("nr.sock")?;
    let nr2_sock = builder.socket_path("nr2.sock")?;

    let key_a = builder.enroll_key("client_a", &tap_sock)?;
    let unix_tap = UnixFch1Tap::start(tap_sock, b_ing_sock.clone())?;
    let fixture = builder.start()?;
    let tcp_tap = TcpSshTap::start(fixture.port(), Vec::new())?;
    let proxy_kh = fixture.write_known_hosts_for_port(tcp_tap.proxy_port(), "proxy_kh")?;

    let (id_a, id_b, id_d) = (1u16, 2u16, 4u16);
    let (route_a, route_b, route_d) = ("@prot/a:ctrl", "@prot/b:svc", "@prot/d:ctrl");
    let (route_rogue_live, route_rogue_disc) = ("@rogue/live:hijack", "@rogue/disc:hijack");

    let (h_a, h_d) = start_control_pair(fixture.dir(), id_a, id_d, route_a, route_d)?;
    let h_b = start_unix_node_accepting(id_b, &nb_sock, &[route_b])?;
    assert!(accept_link_ssh(h_b, id_a, &b_ing_sock)?);
    assert!(add_link_ssh(
        h_a,
        id_b,
        &tcp_tap.endpoint(),
        fixture.login(),
        &key_a.private_key,
        &proxy_kh,
    )?);

    wait_route(h_a, route_b, 1, id_b, MESH_CONVERGE_TIMEOUT)?;
    wait_route(h_b, route_a, 1, id_a, MESH_CONVERGE_TIMEOUT)?;

    // Part A: Rogue R (node_id=1) dials nb_sock while A--B SSH is live.
    let h_r = start_unix_node(id_a, &nr_sock, &[route_rogue_live])?;
    assert!(add_link_plain(h_r, id_b, &nb_sock)?);
    thread::sleep(SETTLE_TIMEOUT);
    assert_route_absent(h_b, route_rogue_live)?;
    run_roundtrip_rpc(
        h_a,
        h_b,
        60,
        route_b,
        Arg::Str("ssh-uninterrupted".to_owned()),
        1,
        MESH_CONVERGE_TIMEOUT,
    )?;
    assert_eq!(tcp_tap.snapshot().accepted_connections, 1);
    assert_eq!(unix_tap.snapshot().accepted_connections, 1);
    stop_node(h_r)?;

    // Part B: Drop A's outbound SSH link while B remains pinned to id_a; rogue R2 still rejected.
    assert!(drop_link(h_a, id_b)?);
    wait_route_absent(h_b, route_a, MESH_CONVERGE_TIMEOUT)?;
    let h_r2 = start_unix_node(id_a, &nr2_sock, &[route_rogue_disc])?;
    assert!(add_link_plain(h_r2, id_b, &nb_sock)?);
    thread::sleep(SETTLE_TIMEOUT);
    assert_route_absent(h_b, route_rogue_disc)?;
    assert_eq!(stats_i64(h_b, "link_count")?, 0);
    stop_node(h_r2)?;

    // Part C: Verify zero hidden plain retry from an SSH-pinned dialer toward an accepting peer.
    let stalled = StalledTcpListener::start()?;
    let nb2_sock = fixture.dir().join("nb2.sock");
    let na2_sock = fixture.dir().join("na2.sock");
    let route_b2 = "@plain/b2:svc";
    let h_b2 = start_unix_node_accepting(id_b, &nb2_sock, &[route_b2])?;
    let h_a2 = start_unix_node(id_a, &na2_sock, &[])?;
    let stalled_kh = write_dummy_known_hosts(fixture.dir(), 22, "stalled_kh")?;
    assert!(add_link_ssh(
        h_a2,
        id_b,
        &stalled.endpoint(),
        fixture.login(),
        &key_a.private_key,
        &stalled_kh,
    )?);
    wait_until(
        MESH_CONVERGE_TIMEOUT,
        || stalled.accepted_count() >= 1,
        "stalled listener accept",
    )?;
    assert!(add_link_plain(h_a2, id_b, &nb2_sock).is_err());
    thread::sleep(SETTLE_TIMEOUT);
    assert_route_absent(h_a2, route_b2)?;
    assert_eq!(stats_i64(h_b2, "link_count")?, 0);
    verify_control_rpc(h_a, h_d, 61, route_d, "ctrl-after-protected-peer")?;

    stop_node(h_a2)?;
    stop_node(h_b2)?;
    stalled.stop();
    stop_node(h_a)?;
    stop_node(h_b)?;
    stop_node(h_d)?;
    let _tcp_snap = tcp_tap.stop();
    let _unix_snap = unix_tap.stop();
    assert_reaped_fixture(fixture)
}
