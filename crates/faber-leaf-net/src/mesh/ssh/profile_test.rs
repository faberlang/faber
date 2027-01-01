use super::{
    DEFAULT_CONNECT_TIMEOUT_SECS, DEFAULT_SSH_PORT, MAX_CONNECT_TIMEOUT_SECS, MESH_SSH_SUBSYSTEM,
    MIN_CONNECT_TIMEOUT_SECS, OPENSSH_BIN, SshDialProfile, SshEndpoint, SshProfileError,
};
use crate::channel::transport::resolve_endpoint;
use faber_channel_wire::routing::valid_mesh_endpoint;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

#[test]
fn endpoint_parser_accepts_valid_dns_ipv4_and_bracketed_ipv6() {
    let dns_default = SshEndpoint::parse("ssh://Mesh-Node1.Example.COM").unwrap();
    assert_eq!(dns_default.host(), "mesh-node1.example.com");
    assert_eq!(dns_default.port(), DEFAULT_SSH_PORT);
    assert!(!dns_default.is_ipv6());

    let single_label = SshEndpoint::parse("ssh://localhost:2222").unwrap();
    assert_eq!(single_label.host(), "localhost");
    assert_eq!(single_label.port(), 2222);

    let fqdn = SshEndpoint::parse("ssh://relay-01.internal.example.net.:65535").unwrap();
    assert_eq!(fqdn.host(), "relay-01.internal.example.net.");
    assert_eq!(fqdn.port(), 65535);

    let ipv4 = SshEndpoint::parse("ssh://127.0.0.1:2200").unwrap();
    assert_eq!(ipv4.host(), "127.0.0.1");
    assert_eq!(ipv4.port(), 2200);
    assert!(!ipv4.is_ipv6());

    let ipv6_default = SshEndpoint::parse("ssh://[::1]").unwrap();
    assert_eq!(ipv6_default.host(), "::1");
    assert_eq!(ipv6_default.port(), 22);
    assert!(ipv6_default.is_ipv6());

    let ipv6_port = SshEndpoint::parse("ssh://[2001:DB8::1]:2222").unwrap();
    assert_eq!(ipv6_port.host(), "2001:db8::1");
    assert_eq!(ipv6_port.port(), 2222);
    assert!(ipv6_port.is_ipv6());
}

#[test]
fn endpoint_parser_rejects_malformed_schemes_authorities_and_ports() {
    let cases = [
        ("", SshProfileError::InvalidScheme),
        ("example.com", SshProfileError::InvalidScheme),
        ("tcp://127.0.0.1:22", SshProfileError::InvalidScheme),
        ("http://example.com", SshProfileError::InvalidScheme),
        ("SSH://example.com", SshProfileError::InvalidScheme),
        ("ssh://", SshProfileError::InvalidHost),
        ("ssh://:22", SshProfileError::InvalidHost),
        ("ssh://user@example.com", SshProfileError::AmbiguousValue),
        ("ssh://example.com/path", SshProfileError::AmbiguousValue),
        ("ssh://example.com:22/path", SshProfileError::AmbiguousValue),
        ("ssh://example.com?q=1", SshProfileError::AmbiguousValue),
        ("ssh://example.com#frag", SshProfileError::AmbiguousValue),
        ("ssh://example.com ", SshProfileError::AmbiguousValue),
        ("ssh:// example.com", SshProfileError::AmbiguousValue),
        ("ssh://example.com\n", SshProfileError::AmbiguousValue),
        ("ssh://example.com\0", SshProfileError::AmbiguousValue),
        ("ssh://example.com%h", SshProfileError::AmbiguousValue),
        ("ssh://\"example.com\"", SshProfileError::AmbiguousValue),
        ("ssh://'example.com'", SshProfileError::AmbiguousValue),
        ("ssh://example.com\\", SshProfileError::AmbiguousValue),
        ("ssh://[fe80::1%lo0]", SshProfileError::AmbiguousValue),
        ("ssh://[::1%25lo0]", SshProfileError::AmbiguousValue),
        ("ssh://[]", SshProfileError::InvalidHost),
        ("ssh://[::1", SshProfileError::InvalidHost),
        ("ssh://::1", SshProfileError::InvalidHost),
        ("ssh://2001:db8::1", SshProfileError::InvalidHost),
        ("ssh://2001:db8::1:2222", SshProfileError::InvalidHost),
        ("ssh://[::1]extra", SshProfileError::InvalidHost),
        ("ssh://-oProxyCommand=evil", SshProfileError::InvalidHost),
        ("ssh://-oProxyCommand=evil:22", SshProfileError::InvalidHost),
        ("ssh://.", SshProfileError::InvalidHost),
        ("ssh://..", SshProfileError::InvalidHost),
        ("ssh://.example.com", SshProfileError::InvalidHost),
        ("ssh://example..com", SshProfileError::InvalidHost),
        ("ssh://example.com..", SshProfileError::InvalidHost),
        ("ssh://-bad.example.com", SshProfileError::InvalidHost),
        ("ssh://bad-.example.com", SshProfileError::InvalidHost),
        ("ssh://127.0.0.1.", SshProfileError::InvalidHost),
        ("ssh://127.0.0.999", SshProfileError::InvalidHost),
        ("ssh://010.0.0.1", SshProfileError::InvalidHost),
        ("ssh://2130706433", SshProfileError::InvalidHost),
        ("ssh://example.123", SshProfileError::InvalidHost),
        ("ssh://example.com:", SshProfileError::InvalidPort),
        ("ssh://example.com:0", SshProfileError::InvalidPort),
        ("ssh://example.com:022", SshProfileError::InvalidPort),
        ("ssh://example.com:+22", SshProfileError::InvalidPort),
        ("ssh://example.com:-22", SshProfileError::InvalidPort),
        ("ssh://example.com:65536", SshProfileError::InvalidPort),
        ("ssh://example.com:ssh", SshProfileError::InvalidPort),
        ("ssh://[::1]:", SshProfileError::InvalidPort),
        ("ssh://[::1]:0", SshProfileError::InvalidPort),
        ("ssh://[::1]:65536", SshProfileError::InvalidPort),
    ];

    for (raw, expected) in cases {
        assert_eq!(
            SshEndpoint::parse(raw),
            Err(expected),
            "unexpected parse result for {raw:?}"
        );
    }
}

#[test]
fn profile_validates_login_paths_and_timeout_bounds() {
    let ok = SshDialProfile::new(
        "ssh://relay.example.com:2222",
        "faber_mesh.01-node",
        "/var/lib/faber/id_ed25519",
        "/var/lib/faber/known_hosts",
    )
    .unwrap();
    assert_eq!(ok.connect_timeout_secs(), DEFAULT_CONNECT_TIMEOUT_SECS);
    assert!(
        ok.clone()
            .with_connect_timeout_secs(MIN_CONNECT_TIMEOUT_SECS)
            .is_ok()
    );
    assert!(
        ok.clone()
            .with_connect_timeout_secs(MAX_CONNECT_TIMEOUT_SECS)
            .is_ok()
    );
    assert_eq!(
        ok.clone().with_connect_timeout_secs(0),
        Err(SshProfileError::InvalidTimeout)
    );
    assert_eq!(
        ok.with_connect_timeout_secs(MAX_CONNECT_TIMEOUT_SECS + 1),
        Err(SshProfileError::InvalidTimeout)
    );

    let bad_logins = [
        ("", SshProfileError::InvalidLogin),
        (".", SshProfileError::InvalidLogin),
        ("..", SshProfileError::InvalidLogin),
        ("-l", SshProfileError::InvalidLogin),
        ("-oProxyCommand=evil", SshProfileError::InvalidLogin),
        ("user@host", SshProfileError::InvalidLogin),
        ("user/name", SshProfileError::InvalidLogin),
        ("user:name", SshProfileError::InvalidLogin),
        ("user;id", SshProfileError::InvalidLogin),
        ("user name", SshProfileError::AmbiguousValue),
        ("user%u", SshProfileError::AmbiguousValue),
        ("user\n", SshProfileError::AmbiguousValue),
        ("user'name", SshProfileError::AmbiguousValue),
        ("user\\name", SshProfileError::AmbiguousValue),
    ];
    for (login, expected) in bad_logins {
        assert_eq!(
            SshDialProfile::new(
                "ssh://relay.example.com",
                login,
                "/etc/faber/id_ed25519",
                "/etc/faber/known_hosts",
            ),
            Err(expected),
            "expected login rejection for {login:?}"
        );
    }

    let bad_paths = [
        ("", false),
        ("id_ed25519", false),
        ("./id_ed25519", false),
        ("keys/id_ed25519", false),
        ("-oProxyCommand=evil", false),
        ("~/id_ed25519", false),
        ("/var/~/id_ed25519", false),
        ("/var/../id_ed25519", false),
        ("/var/keys/..", false),
        ("/var/my key", true),
        ("/var/keys/\tid_ed25519", true),
        ("/var/keys/id_ed25519\n", true),
        ("/var/keys/id_ed25519\0", true),
        ("/var/keys/%h/id_ed25519", true),
        ("/var/keys/%%id", true),
        ("/var/keys/\"id\"", true),
        ("/var/keys/'id'", true),
        ("/var/keys\\id", true),
    ];
    for (path, is_ambiguous) in bad_paths {
        let expected_id = if is_ambiguous {
            SshProfileError::AmbiguousValue
        } else {
            SshProfileError::InvalidIdentityPath
        };
        assert_eq!(
            SshDialProfile::new(
                "ssh://relay.example.com",
                "faber",
                path,
                "/etc/faber/known_hosts",
            ),
            Err(expected_id),
            "expected identity_file rejection for {path:?}"
        );

        let expected_kh = if is_ambiguous {
            SshProfileError::AmbiguousValue
        } else {
            SshProfileError::InvalidKnownHostsPath
        };
        assert_eq!(
            SshDialProfile::new(
                "ssh://relay.example.com",
                "faber",
                "/etc/faber/id_ed25519",
                path,
            ),
            Err(expected_kh),
            "expected known_hosts_file rejection for {path:?}"
        );
    }
}

#[test]
fn errors_and_profile_debug_never_leak_caller_values() {
    let canary_host = "canary-host.secret.internal";
    let canary_login = "canary_login_secret";
    let canary_id = "/var/canary_secret/id_ed25519";
    let canary_kh = "/var/canary_secret/known_hosts";

    let valid_profile = SshDialProfile::new(
        &format!("ssh://{canary_host}:2222"),
        canary_login,
        canary_id,
        canary_kh,
    )
    .unwrap();
    let profile_debug = format!("{valid_profile:?}");
    for secret in [canary_host, canary_login, canary_id, canary_kh] {
        assert!(
            !profile_debug.contains(secret),
            "profile Debug leaked {secret}: {profile_debug}"
        );
    }

    let failing_cases = [
        SshDialProfile::new(
            &format!("tcp://{canary_host}:22"),
            canary_login,
            canary_id,
            canary_kh,
        ),
        SshDialProfile::new(
            &format!("ssh://-{canary_host}"),
            canary_login,
            canary_id,
            canary_kh,
        ),
        SshDialProfile::new(
            &format!("ssh://{canary_host}:0"),
            canary_login,
            canary_id,
            canary_kh,
        ),
        SshDialProfile::new(
            &format!("ssh://{canary_host} "),
            canary_login,
            canary_id,
            canary_kh,
        ),
        SshDialProfile::new(
            &format!("ssh://{canary_host}"),
            &format!("-{canary_login}"),
            canary_id,
            canary_kh,
        ),
        SshDialProfile::new(
            &format!("ssh://{canary_host}"),
            canary_login,
            format!("relative/{canary_id}"),
            canary_kh,
        ),
        SshDialProfile::new(
            &format!("ssh://{canary_host}"),
            canary_login,
            canary_id,
            format!("relative/{canary_kh}"),
        ),
        valid_profile.with_connect_timeout_secs(0),
    ];

    for res in failing_cases {
        let err = res.unwrap_err();
        let display = err.to_string();
        let debug = format!("{err:?}");
        for secret in [canary_host, canary_login, canary_id, canary_kh] {
            assert!(
                !display.contains(secret),
                "error Display leaked {secret}: {display}"
            );
            assert!(
                !debug.contains(secret),
                "error Debug leaked {secret}: {debug}"
            );
        }
    }
}

#[test]
fn build_launch_plan_captures_exact_argv_and_minimal_env() {
    let profile = SshDialProfile::new(
        "ssh://[2001:db8::1]:2222",
        "mesh_peer",
        "/etc/faber/mesh_id",
        "/etc/faber/mesh_known_hosts",
    )
    .unwrap()
    .with_connect_timeout_secs(15)
    .unwrap();

    let plan = profile.build_launch_plan();
    assert_eq!(plan.program(), OPENSSH_BIN);
    assert_eq!(plan.program(), "/usr/bin/ssh");
    assert_eq!(
        plan.env(),
        &[
            ("PATH".to_owned(), "/usr/bin:/bin".to_owned()),
            ("LC_ALL".to_owned(), "C".to_owned()),
        ]
    );
    assert!(!plan.args().iter().any(|arg| arg == "-n"));

    let expected_args = vec![
        "-F",
        "/dev/null",
        "-T",
        "-e",
        "none",
        "-x",
        "-a",
        "-k",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "-o",
        "UserKnownHostsFile=/etc/faber/mesh_known_hosts",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "IdentityAgent=none",
        "-o",
        "PreferredAuthentications=publickey",
        "-o",
        "PubkeyAuthentication=yes",
        "-o",
        "PasswordAuthentication=no",
        "-o",
        "KbdInteractiveAuthentication=no",
        "-o",
        "GSSAPIAuthentication=no",
        "-o",
        "HostbasedAuthentication=no",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ForwardX11=no",
        "-o",
        "ProxyCommand=none",
        "-o",
        "ProxyJump=none",
        "-o",
        "ControlMaster=no",
        "-o",
        "ControlPath=none",
        "-o",
        "ControlPersist=no",
        "-o",
        "RequestTTY=no",
        "-o",
        "RemoteCommand=none",
        "-o",
        "PermitLocalCommand=no",
        "-o",
        "CanonicalizeHostname=no",
        "-o",
        "EscapeChar=none",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=15",
        "-i",
        "/etc/faber/mesh_id",
        "-l",
        "mesh_peer",
        "-p",
        "2222",
        "-s",
        "--",
        "2001:db8::1",
        MESH_SSH_SUBSYSTEM,
    ];
    assert_eq!(
        plan.args().iter().map(String::as_str).collect::<Vec<_>>(),
        expected_args
    );

    let cmd = plan.to_command();
    assert_eq!(cmd.get_program(), OsStr::new("/usr/bin/ssh"));
    let cmd_args: Vec<&OsStr> = cmd.get_args().collect();
    let expected_os: Vec<&OsStr> = expected_args.iter().map(OsStr::new).collect();
    assert_eq!(cmd_args, expected_os);

    let envs: BTreeMap<&OsStr, Option<&OsStr>> = cmd.get_envs().collect();
    assert_eq!(
        envs,
        BTreeMap::from([
            (OsStr::new("LC_ALL"), Some(OsStr::new("C"))),
            (OsStr::new("PATH"), Some(OsStr::new("/usr/bin:/bin"))),
        ])
    );
}

#[test]
fn openssh_dash_g_enforces_profile_despite_poisoned_ambient_config() {
    if !Path::new(OPENSSH_BIN).exists() {
        return;
    }

    let temp = tempfile::tempdir().unwrap();
    let ssh_dir = temp.path().join(".ssh");
    fs::create_dir(&ssh_dir).unwrap();
    fs::set_permissions(&ssh_dir, fs::Permissions::from_mode(0o700)).unwrap();

    let poisoned_config = ssh_dir.join("config");
    fs::write(
        &poisoned_config,
        "\
Host *
    ProxyCommand echo pwned
    RemoteCommand echo pwned
    ProxyJump jump.evil.invalid
    ControlPath /tmp/evil.sock
    StrictHostKeyChecking no
    User evil
    Port 9999
    ForwardAgent yes
    IdentityAgent /tmp/evil.agent
    RequestTTY yes
    PasswordAuthentication yes
",
    )
    .unwrap();
    fs::set_permissions(&poisoned_config, fs::Permissions::from_mode(0o600)).unwrap();

    let identity_path = temp.path().join("mesh_id");
    let known_hosts_path = temp.path().join("mesh_known_hosts");
    fs::write(&identity_path, "").unwrap();
    fs::write(&known_hosts_path, "").unwrap();

    // Confirm the poisoned config file itself actually overrides defaults when loaded.
    let baseline = Command::new(OPENSSH_BIN)
        .args([
            "-F",
            poisoned_config.to_str().unwrap(),
            "-G",
            "relay.example.invalid",
        ])
        .output()
        .unwrap();
    assert!(baseline.status.success());
    let baseline_stdout = String::from_utf8(baseline.stdout).unwrap();
    assert!(baseline_stdout.lines().any(|line| line == "user evil"));
    assert!(baseline_stdout.lines().any(|line| line == "port 9999"));
    assert!(
        baseline_stdout
            .lines()
            .any(|line| line == "proxycommand echo pwned")
    );

    for (endpoint, expected_host, expected_port) in [
        (
            "ssh://relay.example.invalid:2222",
            "relay.example.invalid",
            "2222",
        ),
        ("ssh://[::1]", "::1", "22"),
    ] {
        let profile = SshDialProfile::new(endpoint, "mesh_peer", &identity_path, &known_hosts_path)
            .unwrap()
            .with_connect_timeout_secs(17)
            .unwrap();
        let plan = profile.build_launch_plan();

        let dash_dash_idx = plan
            .args()
            .iter()
            .position(|arg| arg == "--")
            .expect("launch plan must include -- separator");
        let mut g_args = plan.args().to_vec();
        g_args.insert(dash_dash_idx, "-G".to_owned());

        let output = Command::new(plan.program())
            .args(&g_args)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("LC_ALL", "C")
            .env("HOME", temp.path())
            .env("SSH_AUTH_SOCK", "/tmp/poisoned-agent.sock")
            .env("SSH_ASKPASS", "/tmp/poisoned-askpass")
            .env("DISPLAY", ":0")
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "ssh -G failed (status={:?}): stderr={}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stderr.is_empty(),
            "unexpected ssh -G stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let stdout = String::from_utf8(output.stdout).unwrap();
        let mut kv = BTreeMap::new();
        for line in stdout.lines() {
            if let Some((key, val)) = line.split_once(' ') {
                kv.entry(key.to_owned()).or_insert_with(|| val.to_owned());
            }
        }

        assert_eq!(kv.get("user").map(String::as_str), Some("mesh_peer"));
        assert_eq!(kv.get("hostname").map(String::as_str), Some(expected_host));
        assert_eq!(kv.get("port").map(String::as_str), Some(expected_port));
        assert_eq!(kv.get("batchmode").map(String::as_str), Some("yes"));
        assert_eq!(kv.get("identitiesonly").map(String::as_str), Some("yes"));
        assert_eq!(kv.get("identityagent").map(String::as_str), Some("none"));
        assert_eq!(
            kv.get("preferredauthentications").map(String::as_str),
            Some("publickey")
        );
        assert_eq!(kv.get("forwardagent").map(String::as_str), Some("no"));
        assert_eq!(kv.get("forwardx11").map(String::as_str), Some("no"));
        assert_eq!(
            kv.get("passwordauthentication").map(String::as_str),
            Some("no")
        );
        assert_eq!(
            kv.get("kbdinteractiveauthentication").map(String::as_str),
            Some("no")
        );
        assert_eq!(
            kv.get("gssapiauthentication").map(String::as_str),
            Some("no")
        );
        assert_eq!(
            kv.get("hostbasedauthentication").map(String::as_str),
            Some("no")
        );
        assert_eq!(
            kv.get("clearallforwardings").map(String::as_str),
            Some("yes")
        );
        assert_eq!(kv.get("permitlocalcommand").map(String::as_str), Some("no"));
        assert_eq!(kv.get("escapechar").map(String::as_str), Some("none"));
        assert_eq!(
            kv.get("exitonforwardfailure").map(String::as_str),
            Some("yes")
        );
        assert_eq!(kv.get("connecttimeout").map(String::as_str), Some("17"));
        assert_eq!(
            kv.get("globalknownhostsfile").map(String::as_str),
            Some("/dev/null")
        );
        assert_eq!(
            kv.get("userknownhostsfile").map(String::as_str),
            Some(known_hosts_path.to_str().unwrap())
        );
        assert_eq!(
            kv.get("identityfile").map(String::as_str),
            Some(identity_path.to_str().unwrap())
        );

        assert!(matches!(
            kv.get("stricthostkeychecking").map(String::as_str),
            Some("true" | "yes")
        ));
        assert!(matches!(
            kv.get("updatehostkeys").map(String::as_str),
            Some("false" | "no")
        ));
        assert!(matches!(
            kv.get("controlmaster").map(String::as_str),
            Some("false" | "no")
        ));
        assert!(matches!(
            kv.get("controlpersist").map(String::as_str),
            Some("false" | "no")
        ));
        assert!(matches!(
            kv.get("requesttty").map(String::as_str),
            Some("false" | "no")
        ));
        assert!(matches!(
            kv.get("canonicalizehostname").map(String::as_str),
            Some("false" | "no")
        ));
        assert!(matches!(
            kv.get("pubkeyauthentication").map(String::as_str),
            Some("true" | "yes")
        ));

        for disabled_key in ["proxycommand", "proxyjump", "remotecommand", "controlpath"] {
            assert!(
                kv.get(disabled_key).is_none_or(|val| val == "none"),
                "expected {disabled_key} to be disabled/none, got {:?}",
                kv.get(disabled_key)
            );
        }
    }
}

#[test]
fn generic_mesh_and_transport_endpoints_still_reject_ssh_uris() {
    assert!(!valid_mesh_endpoint("ssh://127.0.0.1:22"));
    assert!(!valid_mesh_endpoint("ssh://relay.example.com:2222"));
    assert!(resolve_endpoint("ssh://127.0.0.1:22").is_err());
    assert!(resolve_endpoint("ssh://[::1]:22").is_err());
}
