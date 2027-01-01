//! Loopback OpenSSH subsystem (`faber-mesh`) + `faber-mesh-stdio` integration tests.

#[path = "mesh_ssh/mod.rs"]
mod mesh_ssh;

use faber_leaf_net::faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, encode_raw_frame,
};
use faber_leaf_net::mesh::ssh::{MESH_SSH_SUBSYSTEM, OPENSSH_BIN, SshDialProfile};
use mesh_ssh::process::{assert_pid_reaped, detect_prerequisites_with, run_ssh_exchange};
use mesh_ssh::recovery::{
    drive_drop_during_setup_reaps_child, drive_kill_during_stream_recovers_without_replay,
    drive_stop_under_load_tears_down_cleanly,
};
use mesh_ssh::scenarios::{drive_mixed_link_relay, drive_two_node_encrypted_hop};
use mesh_ssh::security::{
    drive_changed_host_key_fails_closed, drive_denied_client_key_fails_closed,
    drive_missing_subsystem_fails_closed,
    drive_protected_peer_blocks_ordinary_inbound_and_plain_retry,
    drive_unknown_host_key_fails_closed, drive_wrong_peer_hello_fails_closed,
};
use mesh_ssh::tap::{Fch1DirectionTally, Fch1HeaderParser, WireMarkerScanner};
use mesh_ssh::{
    PrivateDir, SshFixtureBuilder, SshdConfigParams, format_authorized_keys_entry,
    parse_ssh_security_evidence, render_sshd_config, spawn_echo_server, spawn_stalled_server,
};
use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

const LIVE_EXCHANGE_TIMEOUT: Duration = Duration::from_secs(10);

#[test]
fn fixture_config_and_profile_launch_plan_sanity() -> Result<(), String> {
    let dir = PrivateDir::new("fmsh-unit")?;
    let host_key = dir.path().join("host_ed25519");
    let pid_file = dir.path().join("sshd.pid");
    let auth_keys = dir.path().join("authorized_keys");
    let sock_a = dir.path().join("sock_a");
    let client_key = dir.path().join("client_a");
    let known_hosts = dir.path().join("known_hosts");

    let cfg = render_sshd_config(SshdConfigParams {
        port: 22222,
        host_key: &host_key,
        pid_file: &pid_file,
        authorized_keys_file: &auth_keys,
        allow_user: "mesh_peer",
    })?;
    assert!(cfg.contains("ListenAddress 127.0.0.1\n"));
    assert!(cfg.contains("LogLevel DEBUG1\n"));
    assert!(cfg.contains("UsePAM no\n"));
    assert!(cfg.contains("PasswordAuthentication no\n"));
    assert!(cfg.contains(&format!("Subsystem {MESH_SSH_SUBSYSTEM} /usr/bin/false\n")));

    let fake_bin = Path::new("/tmp/faber-mesh-stdio-unit-check");
    let auth_line =
        format_authorized_keys_entry(fake_bin, &sock_a, "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA")?;
    assert!(auth_line.starts_with(&format!(
        "restrict,command=\"{} --socket {}\" ",
        fake_bin.display(),
        sock_a.display()
    )));

    let profile = SshDialProfile::new(
        "ssh://127.0.0.1:22222",
        "mesh_peer",
        &client_key,
        &known_hosts,
    )
    .map_err(|err| format!("valid SshDialProfile rejected: {err}"))?;
    let plan = profile.build_launch_plan();
    assert_eq!(plan.program(), OPENSSH_BIN);
    assert!(plan.args().ends_with(&[
        "-s".to_owned(),
        "--".to_owned(),
        "127.0.0.1".to_owned(),
        MESH_SSH_SUBSYSTEM.to_owned(),
    ]));
    Ok(())
}

#[test]
fn missing_prerequisites_report_actionable_errors() -> Result<(), String> {
    let missing = Path::new("/nonexistent/faber-mesh-test-bin");
    let err = detect_prerequisites_with(missing, &[missing], &[missing], None, missing)
        .err()
        .ok_or_else(|| "expected missing ssh binary error".to_owned())?;
    assert!(
        err.contains(OPENSSH_BIN) || err.contains("OpenSSH client"),
        "unexpected missing ssh diagnostic: {err}"
    );

    let err_keygen =
        detect_prerequisites_with(Path::new("/bin/sh"), &[missing], &[missing], None, missing)
            .err()
            .ok_or_else(|| "expected missing ssh-keygen error".to_owned())?;
    assert!(
        err_keygen.contains("ssh-keygen"),
        "unexpected missing ssh-keygen diagnostic: {err}"
    );

    let err_sshd = detect_prerequisites_with(
        Path::new("/bin/sh"),
        &[Path::new("/bin/sh")],
        &[missing],
        None,
        missing,
    )
    .err()
    .ok_or_else(|| "expected missing sshd error".to_owned())?;
    assert!(
        err_sshd.contains("sshd"),
        "unexpected missing sshd diagnostic: {err}"
    );
    Ok(())
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn openssh_subsystem_bidirectional_binary_roundtrip() -> Result<(), String> {
    let mut builder = SshFixtureBuilder::new()?;
    let sock_a = builder.socket_path("sock_a")?;
    let key_a = builder.enroll_key("client_a", &sock_a)?;
    let echo = spawn_echo_server(&sock_a, None)?;
    let fixture = builder.start()?;

    assert!(fixture.port() > 0);
    assert!(!fixture.login().is_empty());
    assert!(fixture.known_hosts_path().is_file());
    let dir_mode = fs::metadata(fixture.dir())
        .map_err(|err| format!("failed stating fixture dir: {err}"))?
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(dir_mode, 0o700);

    let profile = fixture
        .dial_profile(&key_a)
        .map_err(|err| format!("dial_profile failed: {err}"))?;
    let mut client = fixture.spawn_client(&profile)?;

    // Chunk 1: every byte value 0x00..=0xFF, embedded NULs, and SSH escape bytes `\r~.`
    let mut chunk_one: Vec<u8> = (0u8..=u8::MAX).collect();
    chunk_one.extend_from_slice(b"\x00\x00\r~.\r~\x00\xff\r~.");
    // Chunk 2: >64 KiB fragmented binary payload (96 KiB)
    let mut chunk_two = Vec::with_capacity(96 * 1024);
    for idx in 0..(96 * 1024usize) {
        chunk_two.push(u8::try_from((idx * 37 + 13) & 0xff).unwrap_or(0));
    }
    // Chunk 3: trailing sentinel
    let chunk_three = b"\r~.\x00end-of-stream\xff".to_vec();

    let mut expected = Vec::with_capacity(chunk_one.len() + chunk_two.len() + chunk_three.len());
    expected.extend_from_slice(&chunk_one);
    expected.extend_from_slice(&chunk_two);
    expected.extend_from_slice(&chunk_three);

    let out = run_ssh_exchange(
        &mut client,
        &[&chunk_one, &chunk_two, &chunk_three],
        true,
        LIVE_EXCHANGE_TIMEOUT,
    )?;

    assert!(
        out.status.success(),
        "ssh failed (status={:?}): stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        out.stdout.len(),
        expected.len(),
        "echoed byte length mismatch (stderr={})",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, expected, "binary round-trip bytes differed");
    assert_eq!(echo.accepted_count(), 1);
    echo.stop();
    Ok(())
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn openssh_rejects_unauthorized_key_and_unknown_host() -> Result<(), String> {
    let mut builder = SshFixtureBuilder::new()?;
    let sock_a = builder.socket_path("sock_a")?;
    let key_a = builder.enroll_key("client_a", &sock_a)?;
    let unauth_key = builder.generate_unenrolled_key("unauth_client")?;
    let echo = spawn_echo_server(&sock_a, None)?;
    let fixture = builder.start()?;

    // 1. Unauthorized key must be rejected before touching the Unix socket.
    let unauth_profile = fixture
        .dial_profile(&unauth_key)
        .map_err(|err| format!("unauth dial_profile failed: {err}"))?;
    let mut unauth_client = fixture.spawn_client(&unauth_profile)?;
    let unauth_out = run_ssh_exchange(
        &mut unauth_client,
        &[b"unauthorized-probe"],
        false,
        LIVE_EXCHANGE_TIMEOUT,
    )?;
    assert!(
        !unauth_out.status.success(),
        "expected unauthorized key to fail, got status={:?}",
        unauth_out.status.code()
    );
    assert!(
        unauth_out.stdout.is_empty(),
        "expected 0 stdout bytes on unauthorized rejection, got {} bytes",
        unauth_out.stdout.len()
    );
    assert_eq!(
        echo.accepted_count(),
        0,
        "unauthorized key must never reach the Unix socket"
    );

    // 2. Mismatched host key (`wrong_known_hosts`) must fail strict host verification.
    let bad_host_profile = fixture
        .dial_profile_with_known_hosts(&key_a, fixture.wrong_known_hosts_path())
        .map_err(|err| format!("bad host dial_profile failed: {err}"))?;
    let mut bad_host_client = fixture.spawn_client(&bad_host_profile)?;
    let bad_host_out = run_ssh_exchange(
        &mut bad_host_client,
        &[b"unknown-host-probe"],
        false,
        LIVE_EXCHANGE_TIMEOUT,
    )?;
    assert!(
        !bad_host_out.status.success(),
        "expected unknown host key to fail, got status={:?}",
        bad_host_out.status.code()
    );
    assert!(
        bad_host_out.stdout.is_empty(),
        "expected 0 stdout bytes on host key rejection, got {} bytes",
        bad_host_out.stdout.len()
    );
    assert_eq!(
        echo.accepted_count(),
        0,
        "host key mismatch must never reach the Unix socket"
    );
    Ok(())
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn openssh_binds_each_key_to_its_own_socket_only() -> Result<(), String> {
    let mut builder = SshFixtureBuilder::new()?;
    let sock_a = builder.socket_path("sock_a")?;
    let sock_b = builder.socket_path("sock_b")?;
    let sock_c = builder.socket_path("sock_c")?;
    let key_a = builder.enroll_key("client_a", &sock_a)?;
    let key_b = builder.enroll_key("client_b", &sock_b)?;

    let echo_a = spawn_echo_server(&sock_a, Some(b"SOCKET_A:"))?;
    let echo_b = spawn_echo_server(&sock_b, Some(b"SOCKET_B:"))?;
    let echo_c = spawn_echo_server(&sock_c, Some(b"SOCKET_C:"))?;
    let fixture = builder.start()?;

    let profile_a = fixture
        .dial_profile(&key_a)
        .map_err(|err| format!("profile_a failed: {err}"))?;
    let mut client_a = fixture.spawn_client(&profile_a)?;
    let out_a = run_ssh_exchange(&mut client_a, &[b"alpha"], false, LIVE_EXCHANGE_TIMEOUT)?;
    assert!(
        out_a.status.success(),
        "client_a failed: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );
    assert_eq!(out_a.stdout, b"SOCKET_A:alpha");

    let profile_b = fixture
        .dial_profile(&key_b)
        .map_err(|err| format!("profile_b failed: {err}"))?;
    let mut client_b = fixture.spawn_client(&profile_b)?;
    let out_b = run_ssh_exchange(&mut client_b, &[b"beta"], false, LIVE_EXCHANGE_TIMEOUT)?;
    assert!(
        out_b.status.success(),
        "client_b failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    assert_eq!(out_b.stdout, b"SOCKET_B:beta");

    // Attempt to override the remote command with `--socket <sock_c>` via raw `/usr/bin/ssh` args.
    // `sshd`'s `restrict,command=...` must force `sock_a` and keep `sock_c` untouched.
    let base_plan = profile_a.build_launch_plan();
    let mut raw_args: Vec<String> = Vec::new();
    let mut iter = base_plan.args().iter();
    while let Some(arg) = iter.next() {
        if arg == "-s" {
            continue;
        }
        if arg == MESH_SSH_SUBSYSTEM {
            continue;
        }
        raw_args.push(arg.clone());
    }
    raw_args.push(format!(
        "{} --socket {}",
        fixture.mesh_stdio_bin().display(),
        sock_c.display()
    ));

    let mut raw_cmd = Command::new(base_plan.program());
    raw_cmd.args(&raw_args).env_clear();
    for (k, v) in base_plan.env() {
        raw_cmd.env(OsStr::new(k), OsStr::new(v));
    }
    raw_cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let raw_child = raw_cmd
        .spawn()
        .map_err(|err| format!("failed spawning raw ssh override probe: {err}"))?;
    let mut raw_guard = mesh_ssh::process::ChildGuard::new(raw_child, "ssh-raw-override");
    let raw_out = run_ssh_exchange(&mut raw_guard, &[b"override"], false, LIVE_EXCHANGE_TIMEOUT)?;
    assert!(
        raw_out.status.success(),
        "raw override probe failed: {}",
        String::from_utf8_lossy(&raw_out.stderr)
    );
    assert_eq!(raw_out.stdout, b"SOCKET_A:override");

    assert_eq!(echo_a.accepted_count(), 2);
    assert_eq!(echo_b.accepted_count(), 1);
    assert_eq!(
        echo_c.accepted_count(),
        0,
        "unenrolled socket_c must never receive any connection"
    );
    Ok(())
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn openssh_cleans_up_children_on_timeout_and_error() -> Result<(), String> {
    let mut builder = SshFixtureBuilder::new()?;
    let sock_stalled = builder.socket_path("sock_stalled")?;
    let key_a = builder.enroll_key("client_a", &sock_stalled)?;
    let stalled = spawn_stalled_server(&sock_stalled)?;
    let fixture = builder.start()?;

    assert!(fixture.port() > 0);
    assert!(!fixture.login().is_empty());
    assert!(fixture.known_hosts_path().is_file());
    let dir_mode = fs::metadata(fixture.dir())
        .map_err(|err| format!("failed stating fixture dir: {err}"))?
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(dir_mode, 0o700);

    let profile = fixture
        .dial_profile(&key_a)
        .map_err(|err| format!("dial_profile failed: {err}"))?;
    let mut client = fixture.spawn_client(&profile)?;
    let client_pid = client
        .id()
        .ok_or_else(|| "expected live client PID".to_owned())?;

    let err = run_ssh_exchange(
        &mut client,
        &[b"stalled-payload"],
        false,
        Duration::from_millis(300),
    )
    .err()
    .ok_or_else(|| "expected stalled socket exchange to time out".to_owned())?;
    assert!(
        err.contains("timed out"),
        "unexpected error for stalled exchange: {err}"
    );
    assert_eq!(
        stalled.accepted_count(),
        1,
        "expected stalled server to accept the connection before timeout"
    );

    drop(client);
    assert_pid_reaped(client_pid)?;

    let fixture_dir = fixture.dir().to_path_buf();
    let sshd_pid = fixture
        .sshd_pid()
        .ok_or_else(|| "expected live sshd PID".to_owned())?;
    drop(fixture);
    assert_pid_reaped(sshd_pid)?;
    assert!(
        !fixture_dir.exists(),
        "expected fixture dir {} to be removed on drop",
        fixture_dir.display()
    );
    Ok(())
}

#[test]
fn sshd_security_evidence_parser_extracts_sanitized_fields_only() {
    let lines = vec![
        "debug1: kex: algorithm: mlkem768x25519-sha256".to_owned(),
        "debug1: kex: host key algorithm: ssh-ed25519".to_owned(),
        "debug1: kex: client->server cipher: chacha20-poly1305@openssh.com MAC: <implicit> compression: none".to_owned(),
        "debug1: kex: server->client cipher: chacha20-poly1305@openssh.com MAC: <implicit> compression: none".to_owned(),
        "Accepted publickey for sensitive_user from 127.0.0.1 port 55555 ssh2: ED25519 SHA256:REDACTEDKEY".to_owned(),
    ];
    let evidence = parse_ssh_security_evidence(&lines);
    assert_eq!(
        evidence.kex_algorithms,
        vec!["mlkem768x25519-sha256".to_owned()]
    );
    assert_eq!(
        evidence.client_to_server_ciphers,
        vec!["chacha20-poly1305@openssh.com".to_owned()]
    );
    assert_eq!(
        evidence.server_to_client_ciphers,
        vec!["chacha20-poly1305@openssh.com".to_owned()]
    );
    assert_eq!(evidence.accepted_publickey_count, 1);
    let rendered = format!("{evidence:?}");
    assert!(!rendered.contains("sensitive_user"));
    assert!(!rendered.contains("REDACTEDKEY"));
    assert!(!rendered.contains("55555"));
}

#[test]
fn wire_marker_scanner_and_fch1_header_parser_handle_split_chunks() -> Result<(), String> {
    let markers = vec![b"FCH1".to_vec(), b"MARKER_SPLIT_BOUNDARY".to_vec()];
    let mut scanner = WireMarkerScanner::new(&markers);
    let stream = b"prefix-FC\
H1-middle-MARKER_SPLIT_\
BOUNDARY-suffix";
    let mut total_hits = 0usize;
    for chunk in stream.chunks(3) {
        total_hits += scanner.scan_chunk(chunk);
    }
    assert_eq!(total_hits, 2);

    let frames = vec![
        RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: vec![1, 2, 3],
        },
        RawFrame {
            kind: FrameKind::Dbd,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: vec![4, 5],
        },
        RawFrame {
            kind: FrameKind::Open,
            flags: FLAG_END_STREAM,
            ttl: 128,
            hops: 1,
            conv_id: 1,
            seq: 0,
            deadline_ms: 0,
            route: "@test/unit:op".to_owned(),
            payload: vec![0xaa; 300],
        },
        RawFrame {
            kind: FrameKind::WindowUpdate,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 3,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: 262_144u32.to_le_bytes().to_vec(),
        },
        RawFrame {
            kind: FrameKind::Cancel,
            flags: 0,
            ttl: 128,
            hops: 1,
            conv_id: 5,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: Vec::new(),
        },
    ];
    let mut encoded = Vec::new();
    for frame in &frames {
        encode_raw_frame(frame, &mut encoded)
            .map_err(|err| format!("encode_raw_frame failed: {err}"))?;
    }

    let mut parser = Fch1HeaderParser::default();
    let mut tally = Fch1DirectionTally::default();
    for chunk in encoded.chunks(5) {
        parser.feed(chunk, &mut tally);
    }
    parser.finish(&mut tally);
    assert_eq!(tally.parse_errors, 0);
    assert_eq!(tally.trailing_partial_bytes, 0);
    assert_eq!(tally.hello, 1);
    assert_eq!(tally.dbd, 1);
    assert_eq!(tally.open, 1);
    assert_eq!(tally.open_end_stream, 1);
    assert_eq!(tally.window_update, 1);
    assert_eq!(tally.cancel, 1);
    Ok(())
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_two_node_encrypted_hop_low_to_high_id() -> Result<(), String> {
    drive_two_node_encrypted_hop(1, 2)
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_two_node_encrypted_hop_high_to_low_id() -> Result<(), String> {
    drive_two_node_encrypted_hop(65535, 0)
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_mixed_link_relay_a_ssh_b_non_ssh_c() -> Result<(), String> {
    drive_mixed_link_relay()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_unknown_host_key_fails_closed() -> Result<(), String> {
    drive_unknown_host_key_fails_closed()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_changed_host_key_reconnect_fails_closed() -> Result<(), String> {
    drive_changed_host_key_fails_closed()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_denied_client_key_fails_closed() -> Result<(), String> {
    drive_denied_client_key_fails_closed()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_missing_subsystem_fails_closed() -> Result<(), String> {
    drive_missing_subsystem_fails_closed()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_wrong_peer_hello_fails_closed() -> Result<(), String> {
    drive_wrong_peer_hello_fails_closed()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_protected_peer_blocks_ordinary_inbound_and_plain_retry() -> Result<(), String> {
    drive_protected_peer_blocks_ordinary_inbound_and_plain_retry()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_kill_during_stream_recovers_without_replay() -> Result<(), String> {
    drive_kill_during_stream_recovers_without_replay()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_drop_during_setup_reaps_ssh_child() -> Result<(), String> {
    drive_drop_during_setup_reaps_child()
}

#[test]
#[ignore = "opt-in OpenSSH loopback integration test; run with -- --ignored --test-threads=1"]
fn mesh_ssh_stop_under_load_tears_down_cleanly() -> Result<(), String> {
    drive_stop_under_load_tears_down_cleanly()
}
