//! Real loopback mTLS (`tls://`), WebSocket (`wss://`, `ws://`), and multi-replica
//! failover integration tests using ephemeral OpenSSL certificates.

use crate::protocol::{
    ArtifactContent, ArtifactFile, COORD_DRAIN_ROUTE, COORD_REGISTER_ROUTE, DrainNotice,
    RegisterAck, RegisterRequest, TargetCapability, TargetJobRequest, TargetJobResponse, Tier,
    worker_route,
};
use crate::worker::{
    TargetChecker, TlsOptions, WorkerConnectConfig, run_target_worker_with_link_timeout,
};
use crate::worker_pool::{leaf, map_int, map_str, ok_response};
use faber_leaf::{Arg, Reply};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

struct TestPki {
    _dir: tempfile::TempDir,
    ca_pem: String,
    server_cert_pem: String,
    server_key_pem: String,
    client_cert_pem: String,
    client_key_pem: String,
    rogue_cert_pem: String,
    rogue_key_pem: String,
}

fn run_openssl(args: &[&str], cwd: &Path) {
    let out = Command::new("openssl")
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("run openssl");
    assert!(
        out.status.success(),
        "openssl {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn generate_test_pki() -> TestPki {
    let dir = tempfile::tempdir().expect("create pki tempdir");
    let p = dir.path();

    let ext = "subjectAltName=DNS:localhost,IP:127.0.0.1\n\
               basicConstraints=CA:FALSE\n\
               keyUsage=critical,digitalSignature\n\
               extendedKeyUsage=serverAuth,clientAuth\n";
    fs::write(p.join("leaf.ext"), ext).expect("write leaf ext");

    // Primary trusted CA.
    run_openssl(
        &[
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-keyout",
            "ca.key",
            "-out",
            "ca.pem",
            "-days",
            "1",
            "-subj",
            "/CN=fcw-test-ca",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign,cRLSign",
        ],
        p,
    );
    issue_cert(p, "server", "ca.pem", "ca.key");
    issue_cert(p, "client", "ca.pem", "ca.key");

    // Untrusted rogue CA for negative mTLS rejection checks.
    run_openssl(
        &[
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-keyout",
            "rogue-ca.key",
            "-out",
            "rogue-ca.pem",
            "-days",
            "1",
            "-subj",
            "/CN=fcw-rogue-ca",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign,cRLSign",
        ],
        p,
    );
    issue_cert(p, "rogue", "rogue-ca.pem", "rogue-ca.key");

    TestPki {
        ca_pem: fs::read_to_string(p.join("ca.pem")).expect("read ca"),
        server_cert_pem: fs::read_to_string(p.join("server.pem")).expect("read server cert"),
        server_key_pem: fs::read_to_string(p.join("server.key")).expect("read server key"),
        client_cert_pem: fs::read_to_string(p.join("client.pem")).expect("read client cert"),
        client_key_pem: fs::read_to_string(p.join("client.key")).expect("read client key"),
        rogue_cert_pem: fs::read_to_string(p.join("rogue.pem")).expect("read rogue cert"),
        rogue_key_pem: fs::read_to_string(p.join("rogue.key")).expect("read rogue key"),
        _dir: dir,
    }
}

fn issue_cert(dir: &Path, name: &str, ca_cert: &str, ca_key: &str) {
    let key = format!("{name}.key");
    let csr = format!("{name}.csr");
    let cert = format!("{name}.pem");
    let subj = format!("/CN={name}.fcw.test");
    run_openssl(
        &[
            "req",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-keyout",
            &key,
            "-out",
            &csr,
            "-subj",
            &subj,
        ],
        dir,
    );
    run_openssl(
        &[
            "x509",
            "-req",
            "-in",
            &csr,
            "-CA",
            ca_cert,
            "-CAkey",
            ca_key,
            "-CAcreateserial",
            "-out",
            &cert,
            "-days",
            "1",
            "-extfile",
            "leaf.ext",
        ],
        dir,
    );
}

struct ReplicaChecker {
    replica_tag: String,
    target: String,
}

impl TargetChecker for ReplicaChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        vec![TargetCapability {
            target: self.target.clone(),
            tiers: vec![Tier::Check],
            toolchain_id: format!("replica-{}", self.replica_tag),
            max_payload_bytes: 1024 * 1024,
        }]
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        let mut resp = ok_response(&request.job_id, "check", 1);
        resp.stdout = format!("{}:{}", self.replica_tag, request.case_id).into_bytes();
        resp
    }
}

struct TestCoord {
    handle: i64,
    endpoint: String,
    next_req_id: i64,
}

impl TestCoord {
    fn start(node_id: u16, endpoint: &str, tls: Option<Arg>, headers: Option<Arg>) -> Self {
        let reply = faber_leaf::serve(
            "mesh:start_node",
            &[
                Arg::Int(i64::from(node_id)),
                Arg::Str(endpoint.to_owned()),
                Arg::Strs(vec![
                    COORD_REGISTER_ROUTE.to_owned(),
                    COORD_DRAIN_ROUTE.to_owned(),
                ]),
                tls.unwrap_or(Arg::Nil),
                headers.unwrap_or(Arg::Nil),
                Arg::Bool(true),
            ],
        )
        .expect("mesh:start_node route")
        .expect("start coordinator");
        let Reply::Int(handle) = reply else {
            panic!("expected mesh handle");
        };
        let Reply::Str(addr) = faber_leaf::serve("mesh:addr", &[Arg::Int(handle)])
            .expect("mesh:addr route")
            .expect("read addr")
        else {
            panic!("expected bound addr");
        };
        Self {
            handle,
            endpoint: addr,
            next_req_id: 1,
        }
    }

    fn next_events(&self, timeout_ms: i64) -> Vec<Vec<(String, Reply)>> {
        let Reply::List(items) = faber_leaf::serve(
            "mesh:next_events",
            &[
                Arg::Int(self.handle),
                Arg::Int(timeout_ms),
                Arg::Int(64),
                Arg::Bool(false),
            ],
        )
        .expect("mesh:next_events route")
        .expect("read events") else {
            return Vec::new();
        };
        items
            .into_iter()
            .filter_map(|v| match v {
                Reply::Map(m) => Some(m),
                _ => None,
            })
            .collect()
    }

    fn accept_registers(&self, expected: usize, timeout: Duration) -> Vec<RegisterRequest> {
        let mut regs = Vec::new();
        let deadline = Instant::now() + timeout;
        while regs.len() < expected && Instant::now() < deadline {
            for ev in self.next_events(25) {
                if map_str(&ev, "kind") == Some("request")
                    && map_str(&ev, "route") == Some(COORD_REGISTER_ROUTE)
                {
                    let in_id = map_int(&ev, "in_id").expect("in_id");
                    let payload = ev
                        .iter()
                        .find(|(k, _)| k == "payload")
                        .map(|(_, v)| v)
                        .expect("payload");
                    let req = RegisterRequest::decode_reply(payload).expect("decode register");
                    let ack = RegisterAck {
                        accepted: true,
                        reason: None,
                    };
                    leaf(
                        "mesh:reply",
                        &[
                            Arg::Int(self.handle),
                            Arg::Int(in_id),
                            ack.encode_arg().expect("encode ack"),
                        ],
                    )
                    .expect("send ack");
                    regs.push(req);
                } else if map_str(&ev, "kind") == Some("request")
                    && map_str(&ev, "route") == Some(COORD_DRAIN_ROUTE)
                {
                    let in_id = map_int(&ev, "in_id").expect("in_id");
                    drop(leaf(
                        "mesh:reply",
                        &[Arg::Int(self.handle), Arg::Int(in_id), Arg::Bool(true)],
                    ));
                }
            }
        }
        regs
    }

    fn wait_route(&self, route: &str, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(Reply::Map(entries)) = leaf("mesh:routes", &[Arg::Int(self.handle)])
                && let Some((_, Reply::List(routes))) = entries.iter().find(|(k, _)| k == "routes")
                && routes
                    .iter()
                    .any(|r| matches!(r, Reply::Map(row) if map_str(row, "route") == Some(route)))
            {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("timed out waiting for route {route}");
    }

    fn call_job(&mut self, route: &str, job_id: &str, target: &str) -> i64 {
        let req = TargetJobRequest {
            job_id: job_id.to_owned(),
            case_id: format!("case-{job_id}"),
            target: target.to_owned(),
            tier: Tier::Check,
            entry: "main.rs".to_owned(),
            files: vec![ArtifactFile {
                path: "main.rs".to_owned(),
                content: ArtifactContent::Text("fn main() {}\n".to_owned()),
            }],
            args: Vec::new(),
            stdin: None,
            timeout_ms: 2_000,
        };
        let req_id = self.next_req_id;
        self.next_req_id += 1;
        leaf(
            "mesh:call_async",
            &[
                Arg::Int(self.handle),
                Arg::Int(req_id),
                Arg::Str(route.to_owned()),
                req.encode_arg().expect("encode job"),
            ],
        )
        .expect("call_async");
        req_id
    }

    fn wait_reply(
        &self,
        target_req_id: i64,
        timeout: Duration,
    ) -> (TargetJobResponse, Vec<DrainNotice>) {
        let mut drains = Vec::new();
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            for ev in self.next_events(25) {
                match map_str(&ev, "kind") {
                    Some("reply") if map_int(&ev, "req_id") == Some(target_req_id) => {
                        let ok = matches!(
                            ev.iter().find(|(k, _)| k == "ok").map(|(_, v)| v),
                            Some(Reply::Bool(true))
                        );
                        assert!(ok, "job reply failed: {ev:?}");
                        let data = ev
                            .iter()
                            .find(|(k, _)| k == "data")
                            .map(|(_, v)| v)
                            .expect("reply data");
                        return (
                            TargetJobResponse::decode_reply(data).expect("decode resp"),
                            drains,
                        );
                    }
                    Some("request") if map_str(&ev, "route") == Some(COORD_DRAIN_ROUTE) => {
                        let in_id = map_int(&ev, "in_id").expect("in_id");
                        let payload = ev
                            .iter()
                            .find(|(k, _)| k == "payload")
                            .map(|(_, v)| v)
                            .expect("drain payload");
                        drains.push(DrainNotice::decode_reply(payload).expect("decode drain"));
                        drop(leaf(
                            "mesh:reply",
                            &[Arg::Int(self.handle), Arg::Int(in_id), Arg::Bool(true)],
                        ));
                    }
                    _ => {}
                }
            }
        }
        panic!("timed out waiting for reply {target_req_id}");
    }

    fn stop(self) {
        leaf("mesh:stop_node", &[Arg::Int(self.handle)]).expect("stop coordinator");
    }
}

fn server_tls_arg(pki: &TestPki) -> Arg {
    Arg::Map(vec![
        ("cert".to_owned(), Arg::Str(pki.server_cert_pem.clone())),
        ("key".to_owned(), Arg::Str(pki.server_key_pem.clone())),
        ("ca".to_owned(), Arg::Str(pki.ca_pem.clone())),
    ])
}

fn client_tls_opts(pki: &TestPki, trusted: bool) -> TlsOptions {
    TlsOptions {
        ca: Some(pki.ca_pem.clone()),
        cert: Some(if trusted {
            pki.client_cert_pem.clone()
        } else {
            pki.rogue_cert_pem.clone()
        }),
        key: Some(if trusted {
            pki.client_key_pem.clone()
        } else {
            pki.rogue_key_pem.clone()
        }),
        server_name: Some("localhost".to_owned()),
        pinned_peers: Vec::new(),
    }
}

fn assert_two_replica_fanout_and_failover(
    coord: &mut TestCoord,
    r1_cfg: WorkerConnectConfig,
    r2_cfg: WorkerConnectConfig,
) {
    let r1_route = worker_route(&r1_cfg.worker_id);
    let r2_route = worker_route(&r2_cfg.worker_id);

    let cancel1 = Arc::new(AtomicBool::new(false));
    let cancel2 = Arc::new(AtomicBool::new(false));
    let c1 = Arc::clone(&cancel1);
    let c2 = Arc::clone(&cancel2);

    let t1 = thread::spawn(move || {
        run_target_worker_with_link_timeout(
            r1_cfg,
            vec![Box::new(ReplicaChecker {
                replica_tag: "r1".to_owned(),
                target: "rust".to_owned(),
            })],
            c1,
            Duration::from_secs(3),
        )
    });
    let t2 = thread::spawn(move || {
        run_target_worker_with_link_timeout(
            r2_cfg,
            vec![Box::new(ReplicaChecker {
                replica_tag: "r2".to_owned(),
                target: "rust".to_owned(),
            })],
            c2,
            Duration::from_secs(3),
        )
    });

    let regs = coord.accept_registers(2, Duration::from_secs(6));
    assert_eq!(regs.len(), 2, "both replicas must register");
    coord.wait_route(&r1_route, Duration::from_secs(4));
    coord.wait_route(&r2_route, Duration::from_secs(4));

    // Dispatch round-robin across worker-unique routes to prove both replicas receive work.
    let mut seen_r1 = 0;
    let mut seen_r2 = 0;
    for i in 0..4 {
        let route = if i % 2 == 0 { &r1_route } else { &r2_route };
        let req_id = coord.call_job(route, &format!("fan-{i}"), "rust");
        let (resp, _) = coord.wait_reply(req_id, Duration::from_secs(4));
        assert!(resp.ok);
        let text = String::from_utf8_lossy(&resp.stdout);
        if text.starts_with("r1:") {
            seen_r1 += 1;
        } else if text.starts_with("r2:") {
            seen_r2 += 1;
        }
    }
    assert_eq!(seen_r1, 2);
    assert_eq!(seen_r2, 2);

    // Kill replica 1 mid-run; replica 2 must complete remaining jobs cleanly.
    cancel1.store(true, Ordering::Release);
    let s1 = t1.join().expect("join r1").expect("r1 clean exit");
    assert_eq!(s1.jobs_completed, 2);

    for i in 0..3 {
        let req_id = coord.call_job(&r2_route, &format!("after-kill-{i}"), "rust");
        let (resp, _) = coord.wait_reply(req_id, Duration::from_secs(4));
        assert!(resp.ok);
        assert!(String::from_utf8_lossy(&resp.stdout).starts_with("r2:"));
    }

    cancel2.store(true, Ordering::Release);
    let s2 = t2.join().expect("join r2").expect("r2 clean exit");
    assert_eq!(s2.jobs_completed, 5);
}

#[cfg(unix)]
#[test]
fn mtls_two_replicas_receive_jobs_survive_kill_and_reject_rogue_cert() {
    let pki = generate_test_pki();
    let mut coord = TestCoord::start(
        65_000,
        "tls://127.0.0.1:0",
        Some(server_tls_arg(&pki)),
        None,
    );

    // Negative check: rogue client cert signed by untrusted CA must fail to register.
    let rogue_cfg = WorkerConnectConfig {
        worker_id: "mtls-rogue".to_owned(),
        node_id: 99,
        coord_node_id: 65_000,
        coord_endpoint: coord.endpoint.clone(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024 * 1024,
        tls: Some(client_tls_opts(&pki, false)),
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 0,
        reconnect_base_delay: Duration::ZERO,
        reconnect_max_delay: Duration::ZERO,
    };
    let rogue_res = run_target_worker_with_link_timeout(
        rogue_cfg,
        vec![Box::new(ReplicaChecker {
            replica_tag: "rogue".to_owned(),
            target: "rust".to_owned(),
        })],
        Arc::new(AtomicBool::new(false)),
        Duration::from_millis(600),
    );
    assert!(rogue_res.is_err(), "rogue mTLS cert must be rejected");

    let r1 = WorkerConnectConfig {
        worker_id: "mtls-r1".to_owned(),
        node_id: 1,
        coord_node_id: 65_000,
        coord_endpoint: coord.endpoint.clone(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 2,
        max_inflight_bytes: 1024 * 1024,
        tls: Some(client_tls_opts(&pki, true)),
        ws_headers: BTreeMap::new(),
        max_reconnect_attempts: 2,
        reconnect_base_delay: Duration::from_millis(20),
        reconnect_max_delay: Duration::from_millis(100),
    };
    let r2 = WorkerConnectConfig {
        worker_id: "mtls-r2".to_owned(),
        node_id: 2,
        ..r1.clone()
    };
    assert_two_replica_fanout_and_failover(&mut coord, r1, r2);
    coord.stop();
}

#[cfg(unix)]
#[test]
fn wss_two_replicas_enforce_auth_header_and_survive_kill() {
    let pki = generate_test_pki();
    let auth_arg = Arg::Map(vec![(
        "Authorization".to_owned(),
        Arg::Str("Bearer wss-secret".to_owned()),
    )]);
    let mut coord = TestCoord::start(
        65_000,
        "wss://127.0.0.1:0/fch1",
        Some(server_tls_arg(&pki)),
        Some(auth_arg),
    );

    // Negative check: wrong auth header must be rejected during HTTP upgrade.
    let mut bad_headers = BTreeMap::new();
    bad_headers.insert("Authorization".to_owned(), "Bearer wrong".to_owned());
    let bad_cfg = WorkerConnectConfig {
        worker_id: "wss-bad".to_owned(),
        node_id: 20,
        coord_node_id: 65_000,
        coord_endpoint: coord.endpoint.clone(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024 * 1024,
        tls: Some(client_tls_opts(&pki, true)),
        ws_headers: bad_headers,
        max_reconnect_attempts: 0,
        reconnect_base_delay: Duration::ZERO,
        reconnect_max_delay: Duration::ZERO,
    };
    let bad_res = run_target_worker_with_link_timeout(
        bad_cfg,
        vec![Box::new(ReplicaChecker {
            replica_tag: "bad".to_owned(),
            target: "rust".to_owned(),
        })],
        Arc::new(AtomicBool::new(false)),
        Duration::from_millis(600),
    );
    assert!(bad_res.is_err(), "unauthorized wss worker must be rejected");

    let mut good_headers = BTreeMap::new();
    good_headers.insert("Authorization".to_owned(), "Bearer wss-secret".to_owned());
    let r1 = WorkerConnectConfig {
        worker_id: "wss-r1".to_owned(),
        node_id: 10,
        coord_node_id: 65_000,
        coord_endpoint: coord.endpoint.clone(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 2,
        max_inflight_bytes: 1024 * 1024,
        tls: Some(client_tls_opts(&pki, true)),
        ws_headers: good_headers,
        max_reconnect_attempts: 2,
        reconnect_base_delay: Duration::from_millis(20),
        reconnect_max_delay: Duration::from_millis(100),
    };
    let r2 = WorkerConnectConfig {
        worker_id: "wss-r2".to_owned(),
        node_id: 11,
        ..r1.clone()
    };
    assert_two_replica_fanout_and_failover(&mut coord, r1, r2);
    coord.stop();
}

#[cfg(unix)]
#[test]
fn ws_plain_enforces_auth_header_and_serves_jobs() {
    let auth_arg = Arg::Map(vec![(
        "Authorization".to_owned(),
        Arg::Str("Bearer plain-secret".to_owned()),
    )]);
    let mut coord = TestCoord::start(65_000, "ws://127.0.0.1:0/fch1", None, Some(auth_arg));

    let mut wrong = BTreeMap::new();
    wrong.insert("Authorization".to_owned(), "Bearer nope".to_owned());
    let bad_cfg = WorkerConnectConfig {
        worker_id: "ws-bad".to_owned(),
        node_id: 30,
        coord_node_id: 65_000,
        coord_endpoint: coord.endpoint.clone(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024 * 1024,
        tls: None,
        ws_headers: wrong,
        max_reconnect_attempts: 0,
        reconnect_base_delay: Duration::ZERO,
        reconnect_max_delay: Duration::ZERO,
    };
    assert!(
        run_target_worker_with_link_timeout(
            bad_cfg,
            vec![Box::new(ReplicaChecker {
                replica_tag: "bad".to_owned(),
                target: "rust".to_owned(),
            })],
            Arc::new(AtomicBool::new(false)),
            Duration::from_millis(600),
        )
        .is_err()
    );

    let mut right = BTreeMap::new();
    right.insert("Authorization".to_owned(), "Bearer plain-secret".to_owned());
    let cfg = WorkerConnectConfig {
        worker_id: "ws-ok".to_owned(),
        node_id: 31,
        coord_node_id: 65_000,
        coord_endpoint: coord.endpoint.clone(),
        listen_endpoint: "tcp://127.0.0.1:0".to_owned(),
        slots: 1,
        max_inflight_bytes: 1024 * 1024,
        tls: None,
        ws_headers: right,
        max_reconnect_attempts: 1,
        reconnect_base_delay: Duration::from_millis(20),
        reconnect_max_delay: Duration::from_millis(100),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let c = Arc::clone(&cancel);
    let t = thread::spawn(move || {
        run_target_worker_with_link_timeout(
            cfg,
            vec![Box::new(ReplicaChecker {
                replica_tag: "ws".to_owned(),
                target: "rust".to_owned(),
            })],
            c,
            Duration::from_secs(3),
        )
    });
    assert_eq!(coord.accept_registers(1, Duration::from_secs(4)).len(), 1);
    coord.wait_route("corpus:w/ws-ok", Duration::from_secs(3));
    let req_id = coord.call_job("corpus:w/ws-ok", "ws-1", "rust");
    let (resp, _) = coord.wait_reply(req_id, Duration::from_secs(3));
    assert!(resp.ok);
    assert_eq!(resp.stdout, b"ws:case-ws-1");
    cancel.store(true, Ordering::Release);
    assert_eq!(
        t.join().expect("join ws").expect("ws clean").jobs_completed,
        1
    );
    coord.stop();
}
