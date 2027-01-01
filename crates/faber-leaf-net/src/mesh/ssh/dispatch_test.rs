use super::SshLaunchPlan;
use super::client::{ChildLauncher, TestSupervisorConfig};
use crate::mesh::dispatch::start_node_with_ssh_test_config;
use crate::mesh::{reset_handles, serve};
use crate::{Arg, LeafError, LeafErrorKind, Reply, TEST_LOCK};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

const SECRET_HOST: &str = "bastion.internal.example";
const SECRET_LOGIN: &str = "mesh_secret_operator";
const SECRET_IDENTITY: &str = "/srv/mesh-op/secret_id_ed25519";
const SECRET_KNOWN_HOSTS: &str = "/srv/mesh-op/secret_known_hosts";

struct CleanupGuard;

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        reset_handles();
    }
}

fn lock_mesh() -> (std::sync::MutexGuard<'static, ()>, CleanupGuard) {
    let guard = match TEST_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    reset_handles();
    (guard, CleanupGuard)
}

fn make_launcher<F>(f: F) -> Arc<dyn ChildLauncher>
where
    F: Fn(&SshLaunchPlan) -> Command + Send + Sync + 'static,
{
    Arc::new(f)
}

fn missing_bin_test_config() -> TestSupervisorConfig {
    TestSupervisorConfig {
        launcher: Some(make_launcher(|_| {
            Command::new("/nonexistent/faber-ssh-missing-bin")
        })),
        cancel_grace: Duration::from_millis(20),
    }
}

fn sleeping_test_config() -> TestSupervisorConfig {
    TestSupervisorConfig {
        launcher: Some(make_launcher(|_| {
            let mut cmd = Command::new("/bin/sh");
            cmd.arg("-c").arg("exec sleep 30");
            cmd
        })),
        cancel_grace: Duration::from_millis(20),
    }
}

fn make_dir_with_mode(prefix: &str, mode: u32) -> Option<tempfile::TempDir> {
    let Ok(dir) = tempfile::Builder::new().prefix(prefix).tempdir_in("/tmp") else {
        assert!(false, "failed to create tempdir");
        return None;
    };
    if std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(mode)).is_err() {
        assert!(false, "failed to set permissions on tempdir");
        return None;
    }
    Some(dir)
}

fn valid_ssh_config(timeout: Option<Arg>) -> Arg {
    let mut rows = vec![
        ("user".to_owned(), Arg::Str(SECRET_LOGIN.to_owned())),
        (
            "identity_file".to_owned(),
            Arg::Str(SECRET_IDENTITY.to_owned()),
        ),
        (
            "known_hosts_file".to_owned(),
            Arg::Str(SECRET_KNOWN_HOSTS.to_owned()),
        ),
    ];
    if let Some(t) = timeout {
        rows.push(("connect_timeout_secs".to_owned(), t));
    }
    Arg::Map(rows)
}

fn assert_error_redacted(err: &LeafError, forbidden: &[&str]) {
    assert!(
        err.path().is_empty(),
        "LeafError.path must stay empty, got {:?}",
        err.path()
    );
    let disp = format!("{err}");
    let dbg = format!("{err:?}");
    for needle in forbidden {
        assert!(
            !disp.contains(needle),
            "Display leaked `{needle}` in `{disp}`"
        );
        assert!(!dbg.contains(needle), "Debug leaked `{needle}` in `{dbg}`");
    }
}

fn reply_contains_any(reply: &Reply, needles: &[&str]) -> bool {
    match reply {
        Reply::Str(s) => needles.iter().any(|n| s.contains(n)),
        Reply::List(items) => items.iter().any(|item| reply_contains_any(item, needles)),
        Reply::Map(rows) => rows
            .iter()
            .any(|(k, v)| needles.iter().any(|n| k.contains(n)) || reply_contains_any(v, needles)),
        _ => false,
    }
}

fn field_int(reply: &Reply, key: &str) -> Option<i64> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find_map(|(k, v)| match v {
        Reply::Int(n) if k == key => Some(*n),
        _ => None,
    })
}

fn field_list<'a>(reply: &'a Reply, key: &str) -> Option<&'a [Reply]> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find_map(|(k, v)| match v {
        Reply::List(items) if k == key => Some(items.as_slice()),
        _ => None,
    })
}

fn start_mock_node(node_id: u16, dir: &Path, name: &str, cfg: TestSupervisorConfig) -> Option<i64> {
    let sock = dir.join(name).to_string_lossy().into_owned();
    match start_node_with_ssh_test_config(node_id, &sock, Vec::new(), false, cfg) {
        Ok(h) => Some(h),
        Err(err) => {
            assert!(false, "failed to start test node: {err}");
            None
        }
    }
}

#[test]
fn route_spellings_and_hosted_or_missing_handles() {
    let (_guard, _cleanup) = lock_mesh();

    for op in ["add_link_ssh", "accept_link_ssh"] {
        let canonical = format!("faber:mesh/{op}");
        let legacy = format!("mesh:{op}");
        assert_eq!(faber_leaf_routes::normalize_route(&canonical), legacy);
        assert!(faber_leaf_routes::is_route(&canonical));
        assert!(faber_leaf_routes::is_route(&legacy));
        assert!(crate::mesh::is_route(&legacy));
    }

    let Some(dir) = make_dir_with_mode("fmesh-disp-host-", 0o700) else {
        return;
    };
    let hosted_sock = dir
        .path()
        .join("hosted.sock")
        .to_string_lossy()
        .into_owned();
    let Some(Ok(Reply::Int(hosted_handle))) = serve(
        "mesh:start_node",
        &[
            Arg::Int(10),
            Arg::Str(hosted_sock),
            Arg::Nil,
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(false),
            Arg::Map(vec![
                ("per_connection".to_owned(), Arg::Int(4)),
                ("global".to_owned(), Arg::Int(16)),
                ("payload_bytes".to_owned(), Arg::Int(4096)),
            ]),
        ],
    ) else {
        assert!(false, "expected hosted mesh:start_node to succeed");
        return;
    };

    let ingress_sock = dir.path().join("peer-2.sock");
    let ingress_str = ingress_sock.to_string_lossy().into_owned();
    let dial_endpoint = format!("ssh://{SECRET_HOST}:2222");

    for bad_handle in [999_999_i64, hosted_handle] {
        let Some(Err(dial_err)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(bad_handle),
                Arg::Int(2),
                Arg::Str(dial_endpoint.clone()),
                valid_ssh_config(None),
            ],
        ) else {
            assert!(false, "expected add_link_ssh to reject handle {bad_handle}");
            return;
        };
        assert_eq!(dial_err.kind(), LeafErrorKind::Unavailable);
        assert_error_redacted(
            &dial_err,
            &[
                SECRET_HOST,
                SECRET_LOGIN,
                SECRET_IDENTITY,
                SECRET_KNOWN_HOSTS,
            ],
        );

        let Some(Err(ingress_err)) = serve(
            "mesh:accept_link_ssh",
            &[
                Arg::Int(bad_handle),
                Arg::Int(2),
                Arg::Str(ingress_str.clone()),
            ],
        ) else {
            assert!(
                false,
                "expected accept_link_ssh to reject handle {bad_handle}"
            );
            return;
        };
        assert_eq!(ingress_err.kind(), LeafErrorKind::Unavailable);
        assert_error_redacted(&ingress_err, &[&ingress_str]);
        assert!(!ingress_sock.exists(), "must not bind ingress socket");
    }

    let Some(Ok(Reply::Map(_))) = serve("mesh:stats", &[Arg::Int(hosted_handle)]) else {
        assert!(false, "hosted stats failed");
        return;
    };
    assert_eq!(
        serve("mesh:stop_node", &[Arg::Int(hosted_handle)]),
        Some(Ok(Reply::Bool(true)))
    );
}

#[test]
fn invalid_arguments_and_redaction_leave_zero_side_effects() {
    let (_guard, _cleanup) = lock_mesh();
    let Some(dir) = make_dir_with_mode("fmesh-disp-bad-", 0o700) else {
        return;
    };
    let Some(handle) = start_mock_node(1, dir.path(), "n1.sock", missing_bin_test_config()) else {
        return;
    };

    let forbidden = [
        SECRET_HOST,
        SECRET_LOGIN,
        SECRET_IDENTITY,
        SECRET_KNOWN_HOSTS,
        "secret_extra_value",
        "secret_cmd",
    ];
    let valid_ep = format!("ssh://{SECRET_HOST}:2222");

    // 1. Arity mismatches (too few and extra trailing TLS/WS slots).
    let bad_dial_arities: Vec<Vec<Arg>> = vec![
        vec![],
        vec![Arg::Int(handle)],
        vec![Arg::Int(handle), Arg::Int(2)],
        vec![Arg::Int(handle), Arg::Int(2), Arg::Str(valid_ep.clone())],
        vec![
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str(valid_ep.clone()),
            valid_ssh_config(None),
            Arg::Nil,
        ],
        vec![
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str(valid_ep.clone()),
            valid_ssh_config(None),
            Arg::Map(vec![(
                "ca".to_owned(),
                Arg::Str(SECRET_IDENTITY.to_owned()),
            )]),
            Arg::Map(vec![(
                "Authorization".to_owned(),
                Arg::Str("Bearer secret_extra_value".to_owned()),
            )]),
        ],
    ];
    for args in bad_dial_arities {
        let Some(Err(err)) = serve("mesh:add_link_ssh", &args) else {
            assert!(false, "expected add_link_ssh arity rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    let bad_ingress_arities: Vec<Vec<Arg>> = vec![
        vec![],
        vec![Arg::Int(handle)],
        vec![Arg::Int(handle), Arg::Int(2)],
        vec![
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str(dir.path().join("ok.sock").to_string_lossy().into_owned()),
            Arg::Nil,
        ],
    ];
    for args in bad_ingress_arities {
        let Some(Err(err)) = serve("mesh:accept_link_ssh", &args) else {
            assert!(false, "expected accept_link_ssh arity rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    // 2. Bad types, peer_id range, self-peer.
    for bad_peer in [-1_i64, 65536_i64, 1_i64] {
        let Some(Err(err)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(bad_peer),
                Arg::Str(valid_ep.clone()),
                valid_ssh_config(None),
            ],
        ) else {
            assert!(false, "expected bad peer_id {bad_peer} rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    let Some(Err(bad_type_err)) = serve(
        "mesh:add_link_ssh",
        &[
            Arg::Str("1".to_owned()),
            Arg::Int(2),
            Arg::Str(valid_ep.clone()),
            valid_ssh_config(None),
        ],
    ) else {
        assert!(false, "expected bad handle type rejection");
        return;
    };
    assert_eq!(bad_type_err.kind(), LeafErrorKind::InvalidArgument);

    let Some(Err(bad_cfg_type)) = serve(
        "mesh:add_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str(valid_ep.clone()),
            Arg::Str("not-a-map".to_owned()),
        ],
    ) else {
        assert!(false, "expected non-map config rejection");
        return;
    };
    assert_eq!(bad_cfg_type.kind(), LeafErrorKind::InvalidArgument);

    // 3. Invalid SSH endpoints.
    for bad_ep in [
        format!("tcp://{SECRET_HOST}:22"),
        format!("tls://{SECRET_HOST}:22"),
        format!("ws://{SECRET_HOST}:22"),
        format!("SSH://{SECRET_HOST}:22"),
        format!("ssh://{SECRET_LOGIN}@{SECRET_HOST}:22"),
        "ssh://:22".to_owned(),
        format!("ssh://{SECRET_HOST}:0"),
        format!("ssh://{SECRET_HOST}:65536"),
        format!("ssh://{SECRET_HOST}:notaport"),
    ] {
        let Some(Err(err)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(bad_ep),
                valid_ssh_config(None),
            ],
        ) else {
            assert!(false, "expected invalid SSH endpoint rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    // 4. Missing required config keys.
    for missing in ["user", "identity_file", "known_hosts_file"] {
        let Arg::Map(rows) = valid_ssh_config(None) else {
            assert!(false, "expected map");
            return;
        };
        let filtered: Vec<(String, Arg)> = rows.into_iter().filter(|(k, _)| k != missing).collect();
        let Some(Err(err)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(valid_ep.clone()),
                Arg::Map(filtered),
            ],
        ) else {
            assert!(false, "expected missing key `{missing}` rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    // 5. Duplicate config keys.
    for dup_pair in [
        ("user".to_owned(), Arg::Str(SECRET_LOGIN.to_owned())),
        (
            "identity_file".to_owned(),
            Arg::Str(SECRET_IDENTITY.to_owned()),
        ),
        (
            "known_hosts_file".to_owned(),
            Arg::Str(SECRET_KNOWN_HOSTS.to_owned()),
        ),
        ("connect_timeout_secs".to_owned(), Arg::Int(10)),
    ] {
        let Arg::Map(mut rows) = valid_ssh_config(Some(Arg::Nil)) else {
            assert!(false, "expected map");
            return;
        };
        rows.push(dup_pair);
        let Some(Err(err)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(valid_ep.clone()),
                Arg::Map(rows),
            ],
        ) else {
            assert!(false, "expected duplicate key rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    // 6. Unknown config keys (TLS, WS, command/proxy_command).
    for unknown_key in [
        "ca",
        "cert",
        "key",
        "server_name",
        "insecure_skip_verify",
        "headers",
        "command",
        "proxy_command",
    ] {
        let Arg::Map(mut rows) = valid_ssh_config(None) else {
            assert!(false, "expected map");
            return;
        };
        rows.push((unknown_key.to_owned(), Arg::Str("secret_cmd".to_owned())));
        let Some(Err(err)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(valid_ep.clone()),
                Arg::Map(rows),
            ],
        ) else {
            assert!(false, "expected unknown key `{unknown_key}` rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    // 7. Invalid connect_timeout_secs.
    for bad_timeout in [
        Arg::Int(0),
        Arg::Int(61),
        Arg::Int(-1),
        Arg::Str("10".to_owned()),
    ] {
        let Some(Err(err)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(valid_ep.clone()),
                valid_ssh_config(Some(bad_timeout)),
            ],
        ) else {
            assert!(false, "expected invalid timeout rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &forbidden);
    }

    // 8. Relative / `..` / `~` credential paths.
    for bad_path in [
        "relative/secret_id",
        "/srv/mesh-op/../secret_id",
        "~/secret_id",
    ] {
        let cfg_id = Arg::Map(vec![
            ("user".to_owned(), Arg::Str(SECRET_LOGIN.to_owned())),
            ("identity_file".to_owned(), Arg::Str(bad_path.to_owned())),
            (
                "known_hosts_file".to_owned(),
                Arg::Str(SECRET_KNOWN_HOSTS.to_owned()),
            ),
        ]);
        let Some(Err(err_id)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(valid_ep.clone()),
                cfg_id,
            ],
        ) else {
            assert!(false, "expected bad identity_file rejection");
            return;
        };
        assert_eq!(err_id.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err_id, &[bad_path, SECRET_LOGIN, SECRET_HOST]);

        let cfg_kh = Arg::Map(vec![
            ("user".to_owned(), Arg::Str(SECRET_LOGIN.to_owned())),
            (
                "identity_file".to_owned(),
                Arg::Str(SECRET_IDENTITY.to_owned()),
            ),
            ("known_hosts_file".to_owned(), Arg::Str(bad_path.to_owned())),
        ]);
        let Some(Err(err_kh)) = serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(valid_ep.clone()),
                cfg_kh,
            ],
        ) else {
            assert!(false, "expected bad known_hosts_file rejection");
            return;
        };
        assert_eq!(err_kh.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err_kh, &[bad_path, SECRET_LOGIN, SECRET_HOST]);
    }

    // 9. Bad ingress socket paths, self-peer, unsafe parent (not 0o700), and existing file.
    for bad_sock in [
        "relative/peer.sock",
        "/tmp/../tmp/peer.sock",
        "~/peer.sock",
        "/tmp/dir/",
    ] {
        let Some(Err(err)) = serve(
            "mesh:accept_link_ssh",
            &[Arg::Int(handle), Arg::Int(2), Arg::Str(bad_sock.to_owned())],
        ) else {
            assert!(false, "expected bad socket path rejection");
            return;
        };
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
        assert_error_redacted(&err, &[bad_sock]);
    }

    let self_sock = dir.path().join("self.sock").to_string_lossy().into_owned();
    let Some(Err(self_err)) = serve(
        "mesh:accept_link_ssh",
        &[Arg::Int(handle), Arg::Int(1), Arg::Str(self_sock.clone())],
    ) else {
        assert!(false, "expected self-peer accept_link_ssh rejection");
        return;
    };
    assert_eq!(self_err.kind(), LeafErrorKind::InvalidArgument);
    assert_error_redacted(&self_err, &[&self_sock]);

    let Some(unsafe_dir) = make_dir_with_mode("fmesh-unsafe-", 0o755) else {
        return;
    };
    let unsafe_sock = unsafe_dir
        .path()
        .join("peer2.sock")
        .to_string_lossy()
        .into_owned();
    let Some(Err(perm_err)) = serve(
        "mesh:accept_link_ssh",
        &[Arg::Int(handle), Arg::Int(2), Arg::Str(unsafe_sock.clone())],
    ) else {
        assert!(false, "expected unsafe parent dir rejection");
        return;
    };
    assert_eq!(perm_err.kind(), LeafErrorKind::Permission);
    assert_error_redacted(&perm_err, &[&unsafe_sock]);

    let existing_sock = dir.path().join("existing.sock");
    if std::fs::write(&existing_sock, b"keep-me").is_err() {
        assert!(false, "failed to create existing file");
        return;
    }
    let existing_str = existing_sock.to_string_lossy().into_owned();
    let Some(Err(exists_err)) = serve(
        "mesh:accept_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str(existing_str.clone()),
        ],
    ) else {
        assert!(false, "expected existing socket path rejection");
        return;
    };
    assert_eq!(exists_err.kind(), LeafErrorKind::AlreadyExists);
    assert_error_redacted(&exists_err, &[&existing_str]);
    assert_eq!(
        std::fs::read(&existing_sock).ok().as_deref(),
        Some(b"keep-me".as_slice())
    );

    // Zero side effects: no links, no desired peers, drop_link returns false.
    assert_eq!(
        serve("mesh:drop_link", &[Arg::Int(handle), Arg::Int(2)]),
        Some(Ok(Reply::Bool(false)))
    );
    let Some(Ok(stats)) = serve("mesh:stats", &[Arg::Int(handle)]) else {
        assert!(false, "stats failed");
        return;
    };
    assert_eq!(field_int(&stats, "link_count"), Some(0));
    assert_eq!(field_int(&stats, "desired_count"), Some(0));
}

#[test]
fn lifecycle_idempotence_conflicts_drop_readd_and_snapshot_redaction() {
    let (_guard, _cleanup) = lock_mesh();
    let Some(dir) = make_dir_with_mode("fmesh-disp-life-", 0o700) else {
        return;
    };
    let Some(handle) = start_mock_node(1, dir.path(), "n1.sock", sleeping_test_config()) else {
        return;
    };

    let ep = format!("ssh://{SECRET_HOST}:2222");
    let cfg = valid_ssh_config(Some(Arg::Int(15)));

    // 1. Dial local acceptance + idempotence.
    assert_eq!(
        serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(ep.clone()),
                cfg.clone()
            ],
        ),
        Some(Ok(Reply::Bool(true)))
    );
    assert_eq!(
        serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(ep.clone()),
                cfg.clone()
            ],
        ),
        Some(Ok(Reply::Bool(false)))
    );

    // 2. Transport and role conflicts for peer 2.
    let plain_sock = dir
        .path()
        .join("plain2.sock")
        .to_string_lossy()
        .into_owned();
    let Some(Err(plain_err)) = serve(
        "mesh:add_link",
        &[Arg::Int(handle), Arg::Int(2), Arg::Str(plain_sock.clone())],
    ) else {
        assert!(false, "expected add_link rejection while SSH-pinned");
        return;
    };
    assert_error_redacted(&plain_err, &[SECRET_HOST, SECRET_LOGIN, SECRET_IDENTITY]);

    let conflict_cfg = valid_ssh_config(Some(Arg::Int(30)));
    let Some(Err(diff_profile_err)) = serve(
        "mesh:add_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str(ep.clone()),
            conflict_cfg,
        ],
    ) else {
        assert!(false, "expected conflicting SSH profile rejection");
        return;
    };
    assert_eq!(diff_profile_err.kind(), LeafErrorKind::AlreadyExists);
    assert_error_redacted(
        &diff_profile_err,
        &[
            SECRET_HOST,
            SECRET_LOGIN,
            SECRET_IDENTITY,
            SECRET_KNOWN_HOSTS,
        ],
    );

    let ingress_p2 = dir.path().join("in2.sock");
    let ingress_p2_str = ingress_p2.to_string_lossy().into_owned();
    let Some(Err(role_err)) = serve(
        "mesh:accept_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str(ingress_p2_str.clone()),
        ],
    ) else {
        assert!(false, "expected role conflict on accept_link_ssh");
        return;
    };
    assert_eq!(role_err.kind(), LeafErrorKind::AlreadyExists);
    assert_error_redacted(&role_err, &[&ingress_p2_str]);
    assert!(!ingress_p2.exists());

    // 3. Ingress local acceptance, idempotence, and conflicts for peer 3.
    let ingress_p3 = dir.path().join("in3.sock");
    let ingress_p3_str = ingress_p3.to_string_lossy().into_owned();
    assert_eq!(
        serve(
            "mesh:accept_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(3),
                Arg::Str(ingress_p3_str.clone()),
            ],
        ),
        Some(Ok(Reply::Bool(true)))
    );
    assert!(ingress_p3.exists());
    assert_eq!(
        serve(
            "mesh:accept_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(3),
                Arg::Str(ingress_p3_str.clone()),
            ],
        ),
        Some(Ok(Reply::Bool(false)))
    );

    let ingress_p3_other = dir.path().join("in3-other.sock");
    let ingress_p3_other_str = ingress_p3_other.to_string_lossy().into_owned();
    let Some(Err(diff_sock_err)) = serve(
        "mesh:accept_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(3),
            Arg::Str(ingress_p3_other_str.clone()),
        ],
    ) else {
        assert!(false, "expected conflicting socket rejection");
        return;
    };
    assert_eq!(diff_sock_err.kind(), LeafErrorKind::AlreadyExists);
    assert_error_redacted(&diff_sock_err, &[&ingress_p3_other_str]);
    assert!(!ingress_p3_other.exists());

    let Some(Err(dial_conflict_err)) = serve(
        "mesh:add_link_ssh",
        &[
            Arg::Int(handle),
            Arg::Int(3),
            Arg::Str(ep.clone()),
            cfg.clone(),
        ],
    ) else {
        assert!(false, "expected role conflict on add_link_ssh");
        return;
    };
    assert_eq!(dial_conflict_err.kind(), LeafErrorKind::AlreadyExists);

    // 4. Snapshots contain ZERO credential paths, logins, hosts, or ingress socket paths.
    let snapshot_secrets = [
        SECRET_HOST,
        SECRET_LOGIN,
        SECRET_IDENTITY,
        SECRET_KNOWN_HOSTS,
        ingress_p3_str.as_str(),
    ];
    for route in ["mesh:stats", "mesh:routes", "mesh:endpoints"] {
        let Some(Ok(reply)) = serve(route, &[Arg::Int(handle)]) else {
            assert!(false, "{route} failed");
            return;
        };
        assert!(
            !reply_contains_any(&reply, &snapshot_secrets),
            "{route} leaked SSH secret or socket path: {reply:?}"
        );
    }

    // 5. Explicit drop_link retires SSH pins and removes ingress socket, then re-adding succeeds.
    assert_eq!(
        serve("mesh:drop_link", &[Arg::Int(handle), Arg::Int(2)]),
        Some(Ok(Reply::Bool(true)))
    );
    assert_eq!(
        serve("mesh:drop_link", &[Arg::Int(handle), Arg::Int(2)]),
        Some(Ok(Reply::Bool(false)))
    );
    assert_eq!(
        serve("mesh:drop_link", &[Arg::Int(handle), Arg::Int(3)]),
        Some(Ok(Reply::Bool(true)))
    );
    assert_eq!(
        serve("mesh:drop_link", &[Arg::Int(handle), Arg::Int(3)]),
        Some(Ok(Reply::Bool(false)))
    );
    assert!(!ingress_p3.exists(), "drop_link must remove ingress socket");

    // Re-add peer 2 as ingress and peer 3 as dial after drop.
    assert_eq!(
        serve(
            "mesh:accept_link_ssh",
            &[Arg::Int(handle), Arg::Int(2), Arg::Str(ingress_p2_str)],
        ),
        Some(Ok(Reply::Bool(true)))
    );
    assert!(ingress_p2.exists());
    assert_eq!(
        serve(
            "mesh:add_link_ssh",
            &[Arg::Int(handle), Arg::Int(3), Arg::Str(ep), cfg],
        ),
        Some(Ok(Reply::Bool(true)))
    );
}

#[test]
fn absent_ssh_client_preserves_pin_without_fabricating_link_and_cleans_up() {
    let (_guard, _cleanup) = lock_mesh();
    let Some(dir) = make_dir_with_mode("fmesh-disp-absent-", 0o700) else {
        return;
    };
    let Some(handle) = start_mock_node(1, dir.path(), "n1.sock", missing_bin_test_config()) else {
        return;
    };

    let ep = format!("ssh://{SECRET_HOST}:2222");
    let cfg = valid_ssh_config(Some(Arg::Nil));

    assert_eq!(
        serve(
            "mesh:add_link_ssh",
            &[
                Arg::Int(handle),
                Arg::Int(2),
                Arg::Str(ep.clone()),
                cfg.clone()
            ],
        ),
        Some(Ok(Reply::Bool(true)))
    );

    // Give supervisor worker time to fail ENOENT and deliver SshSupervisorEvent::Failed.
    std::thread::sleep(Duration::from_millis(80));
    if let Some(Ok(stats)) = serve("mesh:stats", &[Arg::Int(handle)]) {
        assert_eq!(field_int(&stats, "link_count"), Some(0));
        assert_eq!(field_list(&stats, "links"), Some(&[][..]));
    } else {
        assert!(false, "stats failed");
        return;
    }

    // No fabricated routes or links.
    let Some(Ok(routes)) = serve("mesh:routes", &[Arg::Int(handle)]) else {
        assert!(false, "routes failed");
        return;
    };
    assert_eq!(field_list(&routes, "links"), Some(&[][..]));
    assert_eq!(field_list(&routes, "routes"), Some(&[][..]));

    // Pin preserved: repeat identical returns false, plain add_link rejected.
    assert_eq!(
        serve(
            "mesh:add_link_ssh",
            &[Arg::Int(handle), Arg::Int(2), Arg::Str(ep), cfg],
        ),
        Some(Ok(Reply::Bool(false)))
    );
    let plain_sock = dir.path().join("plain.sock").to_string_lossy().into_owned();
    assert!(matches!(
        serve(
            "mesh:add_link",
            &[Arg::Int(handle), Arg::Int(2), Arg::Str(plain_sock)],
        ),
        Some(Err(_))
    ));

    assert_eq!(
        serve("mesh:drop_link", &[Arg::Int(handle), Arg::Int(2)]),
        Some(Ok(Reply::Bool(true)))
    );
    assert_eq!(
        serve("mesh:stop_node", &[Arg::Int(handle)]),
        Some(Ok(Reply::Bool(true)))
    );
}

#[test]
fn ordinary_add_link_and_set_endpoints_reject_ssh_uris() {
    let (_guard, _cleanup) = lock_mesh();
    let Some(dir) = make_dir_with_mode("fmesh-disp-untrusted-", 0o700) else {
        return;
    };
    let sock = dir.path().join("n1.sock").to_string_lossy().into_owned();
    let Some(Ok(Reply::Int(handle))) = serve("mesh:start_node", &[Arg::Int(1), Arg::Str(sock)])
    else {
        assert!(false, "start_node failed");
        return;
    };

    let Some(Err(link_err)) = serve(
        "mesh:add_link",
        &[
            Arg::Int(handle),
            Arg::Int(2),
            Arg::Str("ssh://127.0.0.1:22".to_owned()),
        ],
    ) else {
        assert!(false, "expected add_link to reject ssh:// endpoint");
        return;
    };
    assert_eq!(link_err.kind(), LeafErrorKind::InvalidArgument);

    let Some(Err(ep_err)) = serve(
        "mesh:set_endpoints",
        &[
            Arg::Int(handle),
            Arg::Strs(vec!["ssh://127.0.0.1:22".to_owned()]),
        ],
    ) else {
        assert!(false, "expected set_endpoints to reject ssh:// endpoint");
        return;
    };
    assert_eq!(ep_err.kind(), LeafErrorKind::InvalidArgument);

    let Some(Ok(stats)) = serve("mesh:stats", &[Arg::Int(handle)]) else {
        assert!(false, "stats failed");
        return;
    };
    assert_eq!(field_int(&stats, "link_count"), Some(0));
    assert_eq!(field_int(&stats, "desired_count"), Some(0));
    assert_eq!(
        serve("mesh:endpoints", &[Arg::Int(handle)]),
        Some(Ok(Reply::List(Vec::new())))
    );
}
