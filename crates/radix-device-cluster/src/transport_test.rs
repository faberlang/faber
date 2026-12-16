use super::*;
use crate::protocol::*;
use std::thread;

const CA: &[u8] = include_bytes!("../tests/fixtures/ca.cert.der");
const WORKER: &[u8] = include_bytes!("../tests/fixtures/worker.cert.der");
const WORKER_KEY: &[u8] = include_bytes!("../tests/fixtures/worker.key.der");
const COORDINATOR: &[u8] = include_bytes!("../tests/fixtures/coordinator.cert.der");
const COORDINATOR_KEY: &[u8] = include_bytes!("../tests/fixtures/coordinator.key.der");
const OUTSIDER: &[u8] = include_bytes!("../tests/fixtures/outsider.cert.der");
const OUTSIDER_KEY: &[u8] = include_bytes!("../tests/fixtures/outsider.key.der");
const TIMEOUT: Duration = Duration::from_secs(2);

fn credentials(cert: &[u8], key: &[u8]) -> Credentials {
    Credentials {
        certificate_chain: vec![cert.to_vec()],
        private_key_der: key.to_vec(),
        trust_roots: vec![CA.to_vec()],
    }
}
fn client() -> TlsClientConfig {
    TlsClientConfig::new(
        credentials(COORDINATOR, COORDINATOR_KEY),
        [Digest::of(WORKER)],
    )
    .unwrap()
}
fn server() -> TlsServerConfig {
    TlsServerConfig::new(credentials(WORKER, WORKER_KEY), [Digest::of(COORDINATOR)]).unwrap()
}
fn identity(role: ChannelRole) -> Identity {
    Identity {
        worker: WorkerId(u64::from(role != ChannelRole::Coordinator)),
        incarnation: Incarnation([3; 16]),
        role,
    }
}
fn admission(role: ChannelRole) -> Admission {
    Admission {
        protocol: PROTOCOL_VERSION,
        artifact_abi: ARTIFACT_ABI,
        build: Digest::of(b"test-build"),
        identity: identity(role),
        device: DeviceClass::Cpu,
        partitions: 2,
        memory_bytes: 1024,
        threads: 6,
        features: 3,
        limits: Limits::default(),
        partition_descriptors: Vec::new(),
        non_peer_pairs: Vec::new(),
    }
}
fn authorize(channel: &mut Channel, role: ChannelRole, cert: &[u8]) {
    channel
        .authorize(PeerAuthorization {
            job: JobId([1; 16]),
            session: SessionId([2; 16]),
            identity: identity(role),
            certificate: Digest::of(cert),
            capabilities: admission(role),
        })
        .unwrap();
}
fn envelope(message: Message) -> Envelope {
    Envelope {
        job: JobId([1; 16]),
        session: SessionId([2; 16]),
        request: RequestId(1),
        message,
    }
}

fn pair() -> (Channel, Channel) {
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        let mut channel = listener
            .accept(&server(), Limits::default(), TIMEOUT)
            .unwrap();
        authorize(&mut channel, ChannelRole::Coordinator, COORDINATOR);
        channel
    });
    let mut coordinator =
        Channel::connect(address, "localhost", &client(), Limits::default(), TIMEOUT).unwrap();
    authorize(&mut coordinator, ChannelRole::Worker, WORKER);
    (coordinator, worker.join().unwrap())
}

fn admit(coordinator: &mut Channel, worker: &mut Channel) {
    coordinator
        .send(&envelope(Message::Admit(admission(
            ChannelRole::Coordinator,
        ))))
        .unwrap();
    assert!(matches!(
        worker.receive().unwrap(),
        Envelope {
            message: Message::Admit(_),
            ..
        }
    ));
    worker
        .send(&envelope(Message::Admitted(admission(ChannelRole::Worker))))
        .unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Admitted(_),
            ..
        }
    ));
}

fn raw_frame(channel: &mut Channel, payload: &[u8]) {
    let mut header = [0_u8; HEADER_BYTES];
    header[..4].copy_from_slice(&MAGIC);
    header[4..6].copy_from_slice(&PROTOCOL_VERSION.to_be_bytes());
    header[6..10].copy_from_slice(&u32::try_from(payload.len()).unwrap().to_be_bytes());
    channel.stream.write_all(&header).unwrap();
    channel.stream.write_all(payload).unwrap();
    channel.stream.flush().unwrap();
}

#[test]
fn protocol_direct_peer_range_uses_same_authenticated_transport() {
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        let mut worker = listener
            .accept(&server(), Limits::default(), TIMEOUT)
            .unwrap();
        authorize(&mut worker, ChannelRole::Peer, COORDINATOR);
        assert!(matches!(
            worker.receive().unwrap(),
            Envelope {
                message: Message::Admit(_),
                ..
            }
        ));
        worker
            .send(&envelope(Message::Admitted(admission(ChannelRole::Peer))))
            .unwrap();
        let incoming = worker.receive().unwrap();
        assert!(matches!(
            incoming,
            Envelope { message: Message::PeerChunk { data, last: true, .. }, .. } if data == b"halo"
        ));
        worker
            .send(&envelope(Message::Completed {
                completion: CompletionId(5),
            }))
            .unwrap();
        assert!(matches!(
            worker.receive(),
            Err(TransportError::Protocol(ProtocolError::Identity))
        ));
    });
    let mut peer =
        Channel::connect(address, "127.0.0.1", &client(), Limits::default(), TIMEOUT).unwrap();
    authorize(&mut peer, ChannelRole::Peer, WORKER);
    peer.send(&envelope(Message::Admit(admission(ChannelRole::Peer))))
        .unwrap();
    peer.receive().unwrap();
    let handle = RemoteHandle {
        worker: WorkerId(1),
        incarnation: Incarnation([3; 16]),
        id: 1,
        generation: 1,
    };
    peer.send(&envelope(Message::PeerChunk {
        transfer: CompletionId(5),
        destination: handle,
        offset: 0,
        version: Version(3),
        data: b"halo".to_vec(),
        last: true,
    }))
    .unwrap();
    assert!(matches!(
        peer.receive().unwrap(),
        Envelope {
            message: Message::Completed {
                completion: CompletionId(5)
            },
            ..
        }
    ));
    // A valid peer certificate and job membership do not grant allocation authority.
    peer.send(&envelope(Message::Allocate {
        partition: 0,
        handle,
        bytes: 4,
        alignment: 4,
    }))
    .unwrap();
    worker.join().unwrap();
}

#[test]
fn protocol_nonce_malformed_codec_and_hostile_collection_fail_closed() {
    for mode in 0..4 {
        let (mut coordinator, mut worker) = pair();
        admit(&mut coordinator, &mut worker);
        let mut message = envelope(Message::Cancel);
        if mode == 0 {
            message.session = SessionId([9; 16]);
        }
        if mode == 1 {
            message.job = JobId([9; 16]);
        }
        if mode == 2 {
            let handle = RemoteHandle {
                worker: WorkerId(1),
                incarnation: Incarnation([3; 16]),
                id: 1,
                generation: 1,
            };
            message.message = Message::Write {
                handle,
                offset: 0,
                version: Version(1),
                data: vec![0; MAX_CHUNK_BYTES + 1],
                last: true,
                ack: true,
            };
        }
        let mut payload = postcard::to_allocvec(&message).unwrap();
        if mode == 3 {
            payload.push(255);
        }
        let sender = thread::spawn(move || raw_frame(&mut coordinator, &payload));
        let expected = if mode < 2 {
            ProtocolError::Session
        } else {
            ProtocolError::Malformed
        };
        assert!(matches!(worker.receive(),Err(TransportError::Protocol(error)) if error==expected));
        sender.join().unwrap();
        assert!(worker.phase == Phase::Closed);
    }
}

#[test]
fn protocol_slow_partial_records_cannot_restart_total_deadline() {
    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    worker.timeout = Duration::from_millis(70);
    let sender = thread::spawn(move || {
        let mut header = [0_u8; HEADER_BYTES];
        header[..4].copy_from_slice(&MAGIC);
        header[4..6].copy_from_slice(&PROTOCOL_VERSION.to_be_bytes());
        header[6..10].copy_from_slice(&100_u32.to_be_bytes());
        coordinator.stream.write_all(&header).unwrap();
        coordinator.stream.flush().unwrap();
        for _ in 0..10 {
            thread::sleep(Duration::from_millis(20));
            if coordinator
                .stream
                .write_all(&[0])
                .and_then(|()| coordinator.stream.flush())
                .is_err()
            {
                break;
            }
        }
    });
    let started = Instant::now();
    assert!(matches!(worker.receive(), Err(TransportError::Deadline)));
    assert!(started.elapsed() < Duration::from_millis(200));
    sender.join().unwrap();
}

#[test]
fn protocol_no_client_certificate_fails_mutual_tls() {
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        assert!(
            listener
                .accept(&server(), Limits::default(), TIMEOUT)
                .is_err()
        );
    });
    let roots = roots(&credentials(COORDINATOR, COORDINATOR_KEY)).unwrap();
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    let config = TlsClientConfig {
        config: Arc::new(config),
        peers: BTreeSet::from([Digest::of(WORKER)]),
    };
    // TLS 1.3 can let the client observe the server's certificate before the server
    // rejects missing client credentials; any subsequent application read fails.
    if let Ok(mut channel) =
        Channel::connect(address, "localhost", &config, Limits::default(), TIMEOUT)
    {
        authorize(&mut channel, ChannelRole::Worker, WORKER);
        assert!(channel.receive().is_err());
    }
    worker.join().unwrap();
}

#[test]
fn protocol_tcp_mtls_roundtrip_admission_and_distinct_completion() {
    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    coordinator
        .send(&envelope(Message::Prepare(ArtifactSpec {
            id: ArtifactId(7),
            abi: ARTIFACT_ABI,
            kind: ArtifactKind::CpuImage,
            bytes: 4,
            digest: Digest::of(b"data"),
            entries: Vec::new(),
        })))
        .unwrap();
    assert!(matches!(
        worker.receive().unwrap(),
        Envelope {
            message: Message::Prepare(_),
            ..
        }
    ));
    worker
        .send(&envelope(Message::Accepted {
            request: RequestId(1),
        }))
        .unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Accepted { .. },
            ..
        }
    ));
    worker
        .send(&envelope(Message::Completed {
            completion: CompletionId(7),
        }))
        .unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Completed { .. },
            ..
        }
    ));
}

#[test]
fn protocol_peer_channel_binds_job_role_and_certificate() {
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        let mut worker = listener
            .accept(&server(), Limits::default(), TIMEOUT)
            .unwrap();
        authorize(&mut worker, ChannelRole::Peer, COORDINATOR);
        assert!(matches!(
            worker.receive(),
            Err(TransportError::Protocol(ProtocolError::Identity))
        ));
    });
    let mut peer =
        Channel::connect(address, "127.0.0.1", &client(), Limits::default(), TIMEOUT).unwrap();
    authorize(&mut peer, ChannelRole::Worker, WORKER);
    peer.send(&envelope(Message::Admit(admission(
        ChannelRole::Coordinator,
    ))))
    .unwrap();
    worker.join().unwrap();
}

#[test]
fn protocol_wrong_certificate_pin_is_rejected_on_server() {
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        assert!(matches!(
            listener.accept(&server(), Limits::default(), TIMEOUT),
            Err(TransportError::Protocol(ProtocolError::Identity))
        ));
    });
    let outsider =
        TlsClientConfig::new(credentials(OUTSIDER, OUTSIDER_KEY), [Digest::of(WORKER)]).unwrap();
    let _ = Channel::connect(address, "localhost", &outsider, Limits::default(), TIMEOUT);
    worker.join().unwrap();
}

#[test]
fn protocol_wrong_certificate_pin_is_rejected_on_client() {
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        let _ = listener.accept(&server(), Limits::default(), TIMEOUT);
    });
    let config = TlsClientConfig::new(
        credentials(COORDINATOR, COORDINATOR_KEY),
        [Digest::of(OUTSIDER)],
    )
    .unwrap();
    assert!(matches!(
        Channel::connect(address, "localhost", &config, Limits::default(), TIMEOUT),
        Err(TransportError::Protocol(ProtocolError::Identity))
    ));
    worker.join().unwrap();
}

#[test]
fn protocol_admission_version_build_and_budget_are_fail_closed() {
    for expected in [
        ProtocolError::Version,
        ProtocolError::Build,
        ProtocolError::Budget,
        ProtocolError::Capability,
        ProtocolError::Device,
    ] {
        let (mut coordinator, mut worker) = pair();
        let mut request = admission(ChannelRole::Coordinator);
        match expected {
            ProtocolError::Version => request.protocol += 1,
            ProtocolError::Build => request.build = Digest::of(b"wrong"),
            ProtocolError::Budget => request.memory_bytes += 1,
            ProtocolError::Capability => request.features |= 8,
            ProtocolError::Device => request.device = DeviceClass::Cuda,
            _ => unreachable!(),
        }
        coordinator
            .send(&envelope(Message::Admit(request)))
            .unwrap();
        assert!(
            matches!(worker.receive(), Err(TransportError::Protocol(error)) if error == expected)
        );
        assert!(matches!(
            worker.receive(),
            Err(TransportError::Protocol(ProtocolError::Closed))
        ));
    }
}

#[test]
fn protocol_malformed_length_disconnect_and_deadline_are_bounded() {
    for mode in 0..4 {
        let (mut coordinator, mut worker) = pair();
        admit(&mut coordinator, &mut worker);
        worker.timeout = Duration::from_millis(60);
        let mut header = [0_u8; HEADER_BYTES];
        header[..4].copy_from_slice(&MAGIC);
        header[4..6].copy_from_slice(&PROTOCOL_VERSION.to_be_bytes());
        header[6..10].copy_from_slice(&(if mode == 0 { u32::MAX } else { 99 }).to_be_bytes());
        coordinator.stream.write_all(&header).unwrap();
        coordinator.stream.flush().unwrap();
        if mode == 1 {
            coordinator.abort();
        }
        if mode == 3 {
            coordinator.stream.write_all(&[0, 1, 2]).unwrap();
            coordinator.stream.flush().unwrap();
        }
        let start = Instant::now();
        let error = worker.receive().unwrap_err();
        match mode {
            0 => assert!(matches!(
                error,
                TransportError::Protocol(ProtocolError::Budget)
            )),
            1 => assert!(matches!(error, TransportError::Io(_))),
            _ => assert!(matches!(error, TransportError::Deadline)),
        }
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(worker.phase == Phase::Closed);
    }
}

#[test]
fn protocol_listener_and_tls_handshake_deadlines() {
    let listener = Listener::loopback(0).unwrap();
    let started = Instant::now();
    assert!(matches!(
        listener.accept(&server(), Limits::default(), Duration::from_millis(40)),
        Err(TransportError::Deadline)
    ));
    assert!(started.elapsed() < Duration::from_secs(1));
    let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    assert!(matches!(
        listener.accept(&server(), Limits::default(), Duration::from_millis(40)),
        Err(TransportError::Deadline)
    ));
    drop(socket);
}

#[test]
fn protocol_worker_polling_does_not_consume_a_fresh_tls_handshake_budget() {
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let accepted = std::sync::mpsc::channel();
    let worker = thread::spawn(move || {
        let socket = listener.accept_socket(Duration::from_millis(250)).unwrap();
        accepted.0.send(()).unwrap();
        Channel::accept(
            socket,
            &server(),
            Limits::default(),
            Duration::from_millis(500),
        )
        .unwrap()
    });
    thread::sleep(Duration::from_millis(150));
    let socket = TcpStream::connect(address).unwrap();
    accepted.1.recv_timeout(Duration::from_secs(1)).unwrap();
    // This peer starts TLS after the listener's old total poll deadline.
    // Only the fresh handshake budget may govern this already accepted socket.
    thread::sleep(Duration::from_millis(180));
    let config = client();
    let conn = ClientConnection::new(
        config.config.clone(),
        ServerName::try_from("localhost".to_owned()).unwrap(),
    )
    .unwrap();
    let stream = TlsStream::Client(StreamOwned::new(
        conn,
        DeadlineSocket::new(socket, make_deadline(TIMEOUT).unwrap()),
    ));
    let channel = Channel::finish(stream, &config.peers, Limits::default(), TIMEOUT).unwrap();
    assert_eq!(channel.peer_certificate(), Digest::of(WORKER));
    assert_eq!(
        worker.join().unwrap().peer_certificate(),
        Digest::of(COORDINATOR)
    );
}

#[test]
fn protocol_pipelined_send_batch_and_ip_san_server_names() {
    // parse_server_name handles IPv4, IPv6 (plain and bracketed), DNS names, and rejects empty.
    assert!(matches!(
        parse_server_name("127.0.0.1"),
        Ok(ServerName::IpAddress(_))
    ));
    assert!(matches!(
        parse_server_name("::1"),
        Ok(ServerName::IpAddress(_))
    ));
    assert!(matches!(
        parse_server_name("[::1]"),
        Ok(ServerName::IpAddress(_))
    ));
    assert!(matches!(
        parse_server_name("node-0.cluster.internal"),
        Ok(ServerName::DnsName(_))
    ));
    assert!(parse_server_name("").is_err());

    // Connect using IP-address SAN ("127.0.0.1") and pipeline 8 GPU command frames
    // in a single send_batch before reading any responses.
    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let worker_thread = thread::spawn(move || {
        let mut worker = listener
            .accept(&server(), Limits::default(), TIMEOUT)
            .unwrap();
        authorize(&mut worker, ChannelRole::Coordinator, COORDINATOR);
        assert!(matches!(
            worker.receive().unwrap(),
            Envelope {
                message: Message::Admit(_),
                ..
            }
        ));
        worker
            .send(&envelope(Message::Admitted(admission(ChannelRole::Worker))))
            .unwrap();
        let mut received = Vec::new();
        for _ in 0..8 {
            received.push(worker.receive().unwrap().request);
        }
        worker
            .send(&envelope(Message::Completed {
                completion: CompletionId(99),
            }))
            .unwrap();
        received
    });

    let mut coordinator =
        Channel::connect(address, "127.0.0.1", &client(), Limits::default(), TIMEOUT).unwrap();
    authorize(&mut coordinator, ChannelRole::Worker, WORKER);
    coordinator
        .send(&envelope(Message::Admit(admission(
            ChannelRole::Coordinator,
        ))))
        .unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Admitted(_),
            ..
        }
    ));

    let handle = RemoteHandle {
        worker: WorkerId(1),
        incarnation: Incarnation([3; 16]),
        id: 1,
        generation: 1,
    };
    let mut pipeline = Vec::new();
    for seq in 1..=7u64 {
        pipeline.push(Envelope {
            job: JobId([1; 16]),
            session: SessionId([2; 16]),
            request: RequestId(seq),
            message: Message::ClearRange {
                handle,
                offset: seq * 16,
                bytes: 16,
                version: Version(seq),
            },
        });
    }
    pipeline.push(Envelope {
        job: JobId([1; 16]),
        session: SessionId([2; 16]),
        request: RequestId(8),
        message: Message::Sync {
            partition: 0,
            completion: CompletionId(99),
        },
    });
    coordinator.send_batch(&pipeline).unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Completed {
                completion: CompletionId(99)
            },
            ..
        }
    ));
    let seen = worker_thread.join().unwrap();
    assert_eq!(seen, (1..=8u64).map(RequestId).collect::<Vec<_>>());
}

#[test]
fn receive_idle_survives_idle_past_timeout_and_closes_cleanly() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let worker_thread = thread::spawn(move || {
        let mut worker = listener
            .accept(&server(), Limits::default(), TIMEOUT)
            .unwrap();
        // Deliberately tiny frame timeout; idle wait must outlive it cleanly.
        worker.set_timeout(Duration::from_millis(80)).unwrap();
        authorize(&mut worker, ChannelRole::Coordinator, COORDINATOR);
        assert!(matches!(
            worker.receive().unwrap(),
            Envelope {
                message: Message::Admit(_),
                ..
            }
        ));
        worker
            .send(&envelope(Message::Admitted(admission(ChannelRole::Worker))))
            .unwrap();

        let first = worker
            .receive_idle(Duration::from_millis(30), || {
                worker_stop.load(Ordering::Acquire)
            })
            .unwrap()
            .expect("frame after idle pause");
        assert!(matches!(
            first,
            Envelope {
                message: Message::Inspect,
                ..
            }
        ));
        worker
            .send(&envelope(Message::Completed {
                completion: CompletionId(1),
            }))
            .unwrap();

        // After coordinator sends TLS close_notify while idle, receive_idle returns Ok(None).
        let eof = worker
            .receive_idle(Duration::from_millis(30), || {
                worker_stop.load(Ordering::Acquire)
            })
            .unwrap();
        assert!(eof.is_none(), "expected clean None on peer close_notify");
        worker.close();
    });

    let mut coordinator =
        Channel::connect(address, "127.0.0.1", &client(), Limits::default(), TIMEOUT).unwrap();
    authorize(&mut coordinator, ChannelRole::Worker, WORKER);
    coordinator
        .send(&envelope(Message::Admit(admission(
            ChannelRole::Coordinator,
        ))))
        .unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Admitted(_),
            ..
        }
    ));

    // Sleep 3x longer than the worker's 80ms frame timeout before sending the next command.
    thread::sleep(Duration::from_millis(260));
    coordinator.send(&envelope(Message::Inspect)).unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Completed {
                completion: CompletionId(1)
            },
            ..
        }
    ));
    coordinator.close();
    worker_thread.join().unwrap();
}

#[test]
fn receive_idle_reads_pipelined_batch_and_exits_on_stop() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let listener = Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let worker_thread = thread::spawn(move || {
        let mut worker = listener
            .accept(&server(), Limits::default(), TIMEOUT)
            .unwrap();
        authorize(&mut worker, ChannelRole::Coordinator, COORDINATOR);
        assert!(matches!(
            worker.receive().unwrap(),
            Envelope {
                message: Message::Admit(_),
                ..
            }
        ));
        worker
            .send(&envelope(Message::Admitted(admission(ChannelRole::Worker))))
            .unwrap();

        let mut seen = Vec::new();
        for _ in 0..3 {
            let env = worker
                .receive_idle(Duration::from_millis(30), || {
                    worker_stop.load(Ordering::Acquire)
                })
                .unwrap()
                .expect("batched frame");
            seen.push(env.request);
        }
        worker
            .send(&envelope(Message::Completed {
                completion: CompletionId(3),
            }))
            .unwrap();

        // Wait until stop flag is set, then return Ok(None) promptly.
        let stopped = worker
            .receive_idle(Duration::from_millis(30), || {
                worker_stop.load(Ordering::Acquire)
            })
            .unwrap();
        assert!(stopped.is_none());
        worker.close();
        seen
    });

    let mut coordinator =
        Channel::connect(address, "127.0.0.1", &client(), Limits::default(), TIMEOUT).unwrap();
    authorize(&mut coordinator, ChannelRole::Worker, WORKER);
    coordinator
        .send(&envelope(Message::Admit(admission(
            ChannelRole::Coordinator,
        ))))
        .unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Admitted(_),
            ..
        }
    ));

    let batch = [
        Envelope {
            job: JobId([1; 16]),
            session: SessionId([2; 16]),
            request: RequestId(1),
            message: Message::Inspect,
        },
        Envelope {
            job: JobId([1; 16]),
            session: SessionId([2; 16]),
            request: RequestId(2),
            message: Message::Inspect,
        },
        Envelope {
            job: JobId([1; 16]),
            session: SessionId([2; 16]),
            request: RequestId(3),
            message: Message::Inspect,
        },
    ];
    coordinator.send_batch(&batch).unwrap();
    assert!(matches!(
        coordinator.receive().unwrap(),
        Envelope {
            message: Message::Completed {
                completion: CompletionId(3)
            },
            ..
        }
    ));
    stop.store(true, Ordering::Release);
    let seen = worker_thread.join().unwrap();
    assert_eq!(seen, vec![RequestId(1), RequestId(2), RequestId(3)]);
    coordinator.close();
}

#[test]
fn receive_idle_enforces_deadline_after_partial_tls_record() {
    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    worker.timeout = Duration::from_millis(80);
    let sender = thread::spawn(move || {
        // Send an incomplete TLS application-data record header + 1 byte directly on the socket,
        // then stall longer than `worker.timeout`. `receive_idle` must latch the frame deadline
        // once raw TLS bytes arrive and fail with `Deadline` instead of resetting indefinitely.
        let partial_tls_record = [0x17_u8, 0x03, 0x03, 0x00, 0x40, 0xaa];
        coordinator
            .stream
            .socket()
            .socket
            .write_all(&partial_tls_record)
            .unwrap();
        coordinator.stream.socket().socket.flush().unwrap();
        thread::sleep(Duration::from_millis(300));
    });
    let started = Instant::now();
    assert!(matches!(
        worker.receive_idle(Duration::from_millis(25), || false),
        Err(TransportError::Deadline)
    ));
    assert!(started.elapsed() < Duration::from_millis(250));
    sender.join().unwrap();
}

#[test]
fn receive_idle_enforces_deadline_when_partial_record_follows_complete_frame() {
    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    worker.timeout = Duration::from_millis(80);
    // Queue a complete frame followed immediately by a partial TLS record before the worker
    // reads anything so both land in the kernel socket buffer together.
    let sender = thread::spawn(move || {
        coordinator.send(&envelope(Message::Inspect)).unwrap();
        let partial_tls_record = [0x17_u8, 0x03, 0x03, 0x00, 0x40, 0xbb];
        coordinator
            .stream
            .socket()
            .socket
            .write_all(&partial_tls_record)
            .unwrap();
        coordinator.stream.socket().socket.flush().unwrap();
        thread::sleep(Duration::from_millis(350));
    });
    // Give the sender a brief moment so both the complete frame and partial record are queued
    // before the first receive runs.
    thread::sleep(Duration::from_millis(25));
    let first = worker
        .receive_idle(Duration::from_millis(25), || false)
        .unwrap()
        .expect("complete first frame");
    assert!(matches!(
        first,
        Envelope {
            message: Message::Inspect,
            ..
        }
    ));
    let started = Instant::now();
    assert!(matches!(
        worker.receive_idle(Duration::from_millis(25), || false),
        Err(TransportError::Deadline)
    ));
    assert!(started.elapsed() < Duration::from_millis(250));
    sender.join().unwrap();
}

#[test]
fn receive_idle_ignores_tls13_control_records_and_disables_server_tickets() {
    assert_eq!(
        server().config.send_tls13_tickets,
        0,
        "ephemeral mTLS server must disable TLS 1.3 NewSessionTicket emission"
    );

    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    worker.set_timeout(Duration::from_millis(80)).unwrap();

    let sender = thread::spawn(move || {
        // Trigger a legitimate TLS 1.3 KeyUpdate (zero-plaintext control record) and flush it.
        match &mut coordinator.stream {
            TlsStream::Client(s) => {
                s.conn.refresh_traffic_keys().unwrap();
                s.sock.deadline = make_deadline(TIMEOUT).unwrap();
                while s.conn.wants_write() {
                    s.conn.write_tls(&mut s.sock).unwrap();
                }
                s.sock.flush().unwrap();
            }
            TlsStream::Server(_) => panic!("expected client stream"),
        }
        // Sleep 3x longer than worker.timeout; a complete control record must not latch deadline.
        thread::sleep(Duration::from_millis(260));
        coordinator.send(&envelope(Message::Inspect)).unwrap();
        coordinator.close();
    });

    let msg = worker
        .receive_idle(Duration::from_millis(25), || false)
        .unwrap()
        .expect("frame after KeyUpdate and long idle pause");
    assert!(matches!(
        msg,
        Envelope {
            message: Message::Inspect,
            ..
        }
    ));
    assert!(
        worker
            .receive_idle(Duration::from_millis(25), || false)
            .unwrap()
            .is_none(),
        "expected clean EOF after peer close_notify"
    );
    worker.close();
    sender.join().unwrap();
}

#[test]
fn receive_idle_latches_deadline_on_excessive_zero_plaintext_tls_records() {
    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    worker.set_timeout(Duration::from_millis(80)).unwrap();

    let sender = thread::spawn(move || {
        for _ in 0..=MAX_IDLE_ZERO_PLAINTEXT_RECORDS {
            match &mut coordinator.stream {
                TlsStream::Client(s) => {
                    s.conn.refresh_traffic_keys().unwrap();
                    s.sock.deadline = make_deadline(TIMEOUT).unwrap();
                    while s.conn.wants_write() {
                        if s.conn.write_tls(&mut s.sock).is_err() {
                            return;
                        }
                    }
                    if s.sock.flush().is_err() {
                        return;
                    }
                }
                TlsStream::Server(_) => panic!("expected client stream"),
            }
            thread::sleep(Duration::from_millis(5));
        }
        thread::sleep(Duration::from_millis(300));
    });

    let started = Instant::now();
    assert!(matches!(
        worker.receive_idle(Duration::from_millis(25), || false),
        Err(TransportError::Deadline)
    ));
    assert!(started.elapsed() < Duration::from_millis(500));
    sender.join().unwrap();
}

#[test]
fn receive_idle_respects_should_stop_even_after_partial_record_latches_deadline() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    // Long frame timeout: shutdown must complete within poll interval, never stall for 10s.
    worker.set_timeout(Duration::from_secs(10)).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let trigger_stop = Arc::clone(&stop);

    let sender = thread::spawn(move || {
        let partial_tls_record = [0x17_u8, 0x03, 0x03, 0x00, 0x40, 0xcc];
        coordinator
            .stream
            .socket()
            .socket
            .write_all(&partial_tls_record)
            .unwrap();
        coordinator.stream.socket().socket.flush().unwrap();
        thread::sleep(Duration::from_millis(60));
        trigger_stop.store(true, Ordering::Release);
        thread::sleep(Duration::from_millis(200));
    });

    let started = Instant::now();
    let result = worker
        .receive_idle(Duration::from_millis(25), || stop.load(Ordering::Acquire))
        .unwrap();
    assert!(result.is_none());
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "shutdown stalled after partial TLS record: {:?}",
        started.elapsed()
    );
    sender.join().unwrap();
}

#[test]
fn send_batch_rejects_empty_slice_when_channel_is_closed() {
    let (mut coordinator, mut worker) = pair();
    admit(&mut coordinator, &mut worker);
    coordinator.close();
    assert!(matches!(
        coordinator.send_batch(&[]),
        Err(TransportError::Protocol(ProtocolError::Closed))
    ));
    worker.close();
}

#[cfg(any(unix, windows))]
#[test]
fn channel_enables_tcp_keepalive_on_connected_and_accepted_sockets() {
    #[cfg(unix)]
    fn keepalive_enabled(socket: &TcpStream) -> bool {
        use std::os::fd::AsRawFd as _;

        let mut value: libc::c_int = 0;
        let mut len = libc::socklen_t::try_from(std::mem::size_of_val(&value))
            .expect("socklen fits socklen_t");
        // SAFETY: `socket` is open for this call and `value`/`len` are valid aligned out-pointers.
        let rc = unsafe {
            libc::getsockopt(
                socket.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_KEEPALIVE,
                (&raw mut value).cast::<libc::c_void>(),
                &raw mut len,
            )
        };
        assert_eq!(rc, 0, "getsockopt(SO_KEEPALIVE) failed");
        value != 0
    }

    #[cfg(windows)]
    fn keepalive_enabled(socket: &TcpStream) -> bool {
        use std::os::windows::io::AsRawSocket as _;
        use windows_sys::Win32::Networking::WinSock::{
            SO_KEEPALIVE, SOCKET, SOL_SOCKET, getsockopt,
        };

        let raw = SOCKET::try_from(socket.as_raw_socket()).expect("socket handle fits SOCKET");
        let mut value: i32 = 0;
        let mut len = i32::try_from(std::mem::size_of_val(&value)).expect("socklen fits i32");
        // SAFETY: `socket` is open for this call and `value`/`len` are valid aligned out-pointers.
        let rc = unsafe {
            getsockopt(
                raw,
                SOL_SOCKET,
                SO_KEEPALIVE,
                (&raw mut value).cast::<u8>(),
                &raw mut len,
            )
        };
        assert_eq!(rc, 0, "getsockopt(SO_KEEPALIVE) failed");
        value != 0
    }

    let (mut coordinator, mut worker) = pair();
    assert!(
        keepalive_enabled(&coordinator.stream.socket().socket),
        "SO_KEEPALIVE must be enabled on connected cluster sockets"
    );
    assert!(
        keepalive_enabled(&worker.stream.socket().socket),
        "SO_KEEPALIVE must be enabled on accepted cluster sockets"
    );
    coordinator.close();
    worker.close();
}
