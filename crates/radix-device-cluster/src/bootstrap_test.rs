use super::*;
use crate::{Channel, Limits, Listener, TlsClientConfig, TlsServerConfig};

#[test]
fn ephemeral_pki_mints_working_mtls_credentials_for_coordinator_and_workers() {
    let pki = EphemeralPki::generate().expect("generate ephemeral job PKI");
    let (worker_creds, worker_digest, _inc) = pki
        .issue_worker(
            WorkerId(1),
            &["127.0.0.1".to_owned(), "localhost".to_owned()],
        )
        .expect("issue worker leaf cert");

    let server_tls = TlsServerConfig::new(worker_creds, [pki.coordinator_digest()])
        .expect("build worker server TLS from ephemeral credentials");
    let client_tls = TlsClientConfig::new(pki.coordinator_credentials().clone(), [worker_digest])
        .expect("build coordinator client TLS from ephemeral credentials");

    let listener = Listener::loopback(0).expect("bind loopback listener");
    let addr = listener.local_addr().expect("listener addr");

    let server = std::thread::spawn(move || {
        listener
            .accept(&server_tls, Limits::default(), Duration::from_secs(5))
            .expect("accept ephemeral mTLS channel")
    });
    let client = Channel::connect(
        addr,
        "127.0.0.1",
        &client_tls,
        Limits::default(),
        Duration::from_secs(5),
    )
    .expect("connect ephemeral mTLS channel");
    let accepted = server.join().expect("server thread");

    assert_eq!(client.peer_certificate(), worker_digest);
    assert_eq!(accepted.peer_certificate(), pki.coordinator_digest());
}

#[test]
fn bootstrap_token_redacts_secret_and_rejects_wrong_token_and_tampering() {
    let token = BootstrapToken::new("test-bootstrap-secret-token").expect("valid token");
    assert!(!format!("{token:?}").contains("test-bootstrap-secret"));
    assert!(!format!("{token}").contains("test-bootstrap-secret"));
    assert!(BootstrapToken::new("   ").is_err());
    assert!(BootstrapToken::new("too-short-15chr").is_err());
    assert!(BootstrapToken::new("   short-padded   ").is_err());
    assert!(BootstrapToken::new("exact-16-bytes!!").is_ok());

    let wrong = BootstrapToken::new("wrong-bootstrap-secret-token").expect("wrong token");
    let nonce = [0x42u8; 32];
    let req = JoinRequest {
        protocol: BOOTSTRAP_PROTOCOL_VERSION,
        node_rank: Some(1),
        worker_endpoint: "127.0.0.1:41001".to_owned(),
        server_name: None,
        device: DeviceClass::Cuda,
        device_variant: "fake-cuda".to_owned(),
        partitions: vec![JoinPartitionSpec {
            device_ordinal: Some(0),
            budget_bytes: 128 * 1024 * 1024,
            threads: 0,
        }],
        build: Digest::of(b"test-build"),
        sub_cluster: None,
    };

    let auth = authenticate_join_request(&req, &nonce, &token).expect("sign join request");
    let verified = verify_join_request(&auth, &nonce, &token).expect("verify join request");
    assert_eq!(verified, req);

    assert!(verify_join_request(&auth, &nonce, &wrong).is_err());
    let mut tampered = auth.clone();
    tampered.payload[0] ^= 0xff;
    assert!(verify_join_request(&tampered, &nonce, &token).is_err());

    let reply = JoinReply::Rejected("busy".to_owned());
    let sealed = seal_join_reply(&reply, &nonce, &token).expect("seal join reply");
    assert_eq!(
        open_join_reply(&sealed, &nonce, &token).expect("open join reply"),
        reply
    );
    assert!(open_join_reply(&sealed, &nonce, &wrong).is_err());
    let mut bad_ct = sealed.clone();
    bad_ct.ciphertext[0] ^= 0x01;
    assert!(open_join_reply(&bad_ct, &nonce, &token).is_err());
}

#[test]
fn read_frame_enforces_absolute_deadline_against_trickling_peer() {
    use std::io::Write as _;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let trickler = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept");
        // Advertise a 32-byte payload and trickle 1 byte every 50 ms so each individual read
        // would succeed if the timeout reset per call.
        let _ = sock.write_all(&32u32.to_be_bytes());
        let _ = sock.flush();
        for _ in 0..32 {
            std::thread::sleep(Duration::from_millis(50));
            if sock.write_all(&[0x55]).is_err() {
                break;
            }
            let _ = sock.flush();
        }
    });

    let mut client = TcpStream::connect(addr).expect("connect");
    let started = Instant::now();
    let result: Result<AuthenticatedJoinRequest, BootstrapError> =
        read_frame(&mut client, Duration::from_millis(250));
    let elapsed = started.elapsed();
    let _ = trickler.join();

    assert!(
        matches!(result, Err(BootstrapError::Io(ref err)) if err.kind() == std::io::ErrorKind::TimedOut || err.kind() == std::io::ErrorKind::WouldBlock),
        "expected absolute deadline timeout, got {result:?}"
    );
    assert!(
        elapsed < Duration::from_millis(1200),
        "trickling peer extended read_frame past absolute deadline: {elapsed:?}"
    );
}

#[test]
fn ephemeral_pki_supports_ipv6_and_bracketed_ipv6_sans() {
    let pki = EphemeralPki::generate().expect("generate ephemeral job PKI");
    let (worker_creds, worker_digest, _inc) = pki
        .issue_worker(
            WorkerId(2),
            &["[::1]".to_owned(), "[2001:db8::1]".to_owned()],
        )
        .expect("issue worker cert with bracketed IPv6 SANs");

    let server_tls = TlsServerConfig::new(worker_creds, [pki.coordinator_digest()])
        .expect("build IPv6 worker server TLS");
    let client_tls = TlsClientConfig::new(pki.coordinator_credentials().clone(), [worker_digest])
        .expect("build coordinator client TLS for IPv6 worker");

    // Verify bracketed IPv6 server_name connects cleanly against the worker cert SAN, even over
    // a loopback TCP socket (rustls validates ServerName::IpAddress(::1) against the leaf SAN).
    let listener = Listener::loopback(0).expect("bind loopback listener");
    let addr = listener.local_addr().expect("listener addr");
    let server = std::thread::spawn(move || {
        listener
            .accept(&server_tls, Limits::default(), Duration::from_secs(5))
            .expect("accept IPv6-SAN mTLS channel")
    });
    let client = Channel::connect(
        addr,
        "[::1]",
        &client_tls,
        Limits::default(),
        Duration::from_secs(5),
    )
    .expect("connect with bracketed IPv6 SAN");
    let accepted = server.join().expect("server thread");
    assert_eq!(client.peer_certificate(), worker_digest);
    assert_eq!(accepted.peer_certificate(), pki.coordinator_digest());
}

#[test]
fn bootstrap_frames_reject_trailing_bytes_overflow_timeout_and_pre_auth_oversize() {
    use std::io::Write as _;

    // 1. Timeout overflow fails closed with Protocol error instead of panicking.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let accept_thread = std::thread::spawn(move || {
        let (_sock, _) = listener.accept().expect("accept");
        std::thread::sleep(Duration::from_millis(50));
    });
    let mut client = TcpStream::connect(addr).expect("connect");
    let challenge = Challenge {
        protocol: BOOTSTRAP_PROTOCOL_VERSION,
        nonce: [0x11; 32],
    };
    assert!(matches!(
        write_frame(&mut client, &challenge, Duration::MAX),
        Err(BootstrapError::Protocol(_))
    ));
    assert!(matches!(
        read_frame::<Challenge>(&mut client, Duration::MAX),
        Err(BootstrapError::Protocol(_))
    ));
    drop(client);
    let _ = accept_thread.join();

    // 2. Trailing bytes in postcard frame, verify_join_request, and open_join_reply are rejected.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let sender = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept");
        let mut bytes = postcard::to_allocvec(&challenge).expect("encode challenge");
        bytes.push(0xff); // trailing garbage
        let len = u32::try_from(bytes.len()).expect("len fits u32");
        sock.write_all(&len.to_be_bytes()).expect("write len");
        sock.write_all(&bytes).expect("write payload");
        sock.flush().expect("flush");
    });
    let mut reader = TcpStream::connect(addr).expect("connect");
    assert!(matches!(
        read_frame::<Challenge>(&mut reader, Duration::from_secs(2)),
        Err(BootstrapError::Protocol(_))
    ));
    let _ = sender.join();

    let token = BootstrapToken::new("test-bootstrap-secret-token").expect("token");
    let nonce = [0x33u8; 32];
    let req = JoinRequest {
        protocol: BOOTSTRAP_PROTOCOL_VERSION,
        node_rank: Some(1),
        worker_endpoint: "127.0.0.1:41001".to_owned(),
        server_name: None,
        device: DeviceClass::Cpu,
        device_variant: "cpu".to_owned(),
        partitions: vec![JoinPartitionSpec {
            device_ordinal: None,
            budget_bytes: 1024,
            threads: 1,
        }],
        build: Digest::of(b"test"),
        sub_cluster: None,
    };
    let mut bad_payload = postcard::to_allocvec(&req).expect("encode req");
    bad_payload.push(0xaa);
    let key = hmac::Key::new(hmac::HMAC_SHA256, token.as_bytes());
    let mut ctx = hmac::Context::with_key(&key);
    ctx.update(REQUEST_MAC_DOMAIN);
    ctx.update(&nonce);
    ctx.update(&bad_payload);
    let tag = ctx.sign();
    let bad_auth = AuthenticatedJoinRequest {
        payload: bad_payload,
        mac: tag.as_ref().try_into().expect("32-byte mac"),
    };
    assert!(matches!(
        verify_join_request(&bad_auth, &nonce, &token),
        Err(BootstrapError::Protocol(_))
    ));

    let mut bad_reply_buf =
        postcard::to_allocvec(&JoinReply::Rejected("nope".to_owned())).expect("encode reply");
    bad_reply_buf.push(0xbb);
    let (aead_key, aead_nonce, aad) = derive_reply_aead(&nonce, &token).expect("derive aead");
    aead_key
        .seal_in_place_append_tag(aead_nonce, Aad::from(&aad), &mut bad_reply_buf)
        .expect("seal");
    let bad_sealed = SealedJoinReply {
        ciphertext: bad_reply_buf,
    };
    assert!(matches!(
        open_join_reply(&bad_sealed, &nonce, &token),
        Err(BootstrapError::Protocol(_))
    ));

    // 3. Pre-HMAC receive_join_request caps at 64 KiB while receive_join_reply accepts >64 KiB.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let oversize_len =
        u32::try_from(MAX_BOOTSTRAP_JOIN_REQUEST_BYTES + 1).expect("oversize len fits u32");
    let sender = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept");
        let _ = sock.write_all(&oversize_len.to_be_bytes());
        let _ = sock.flush();
    });
    let mut reader = TcpStream::connect(addr).expect("connect");
    assert!(matches!(
        receive_join_request(&mut reader, Duration::from_secs(2)),
        Err(BootstrapError::Protocol(_))
    ));
    let _ = sender.join();

    let large_reply = SealedJoinReply {
        ciphertext: vec![0x5a; MAX_BOOTSTRAP_JOIN_REQUEST_BYTES + 1024],
    };
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let expected = large_reply.clone();
    let sender = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().expect("accept");
        write_frame(&mut sock, &large_reply, Duration::from_secs(2)).expect("write large reply");
    });
    let mut reader = TcpStream::connect(addr).expect("connect");
    let received =
        receive_join_reply(&mut reader, Duration::from_secs(2)).expect("read large reply");
    assert_eq!(received, expected);
    sender.join().expect("sender thread");
}

#[test]
fn join_sub_cluster_spec_validates_shape_product_and_budgets() {
    let token = BootstrapToken::new("test-bootstrap-secret-token").expect("token");
    let nonce = [0x77u8; 32];
    let mut req = JoinRequest {
        protocol: BOOTSTRAP_PROTOCOL_VERSION,
        node_rank: Some(0),
        worker_endpoint: "127.0.0.1:42000".to_owned(),
        server_name: None,
        device: DeviceClass::Cuda,
        device_variant: "fake-cuda".to_owned(),
        partitions: vec![JoinPartitionSpec {
            device_ordinal: None,
            budget_bytes: 8 * 1024 * 1024,
            threads: 0,
        }],
        build: Digest::of(b"test-build"),
        sub_cluster: Some(JoinSubClusterSpec {
            mesh_shape: vec![64, 8],
            total_partitions: 512,
            per_partition_budget_bytes: 8 * 1024 * 1024,
            total_budget_bytes: 512 * 8 * 1024 * 1024,
        }),
    };
    let auth = authenticate_join_request(&req, &nonce, &token).expect("sign");
    let verified = verify_join_request(&auth, &nonce, &token).expect("verify");
    assert_eq!(verified, req);

    // Mismatched product fails closed.
    req.sub_cluster.as_mut().unwrap().total_partitions = 500;
    let auth_bad = authenticate_join_request(&req, &nonce, &token).expect("sign bad");
    assert!(matches!(
        verify_join_request(&auth_bad, &nonce, &token),
        Err(BootstrapError::Protocol(_))
    ));
}
