use super::{lsa_frame, lsa_payload_for_peer};
use crate::mesh::types::LsaEntry;
use faber_channel_wire::routing::{
    ExtendedDbdEntry, ExtendedLsaData, LsaData, decode_extended_dbd, decode_extended_lsa,
    encode_dbd_summary, encode_endpoint_dbd, encode_extended_lsa, encode_lsa,
    encode_lsa_with_endpoints, merge_extended_lsa, project_extended_dbd,
};

#[test]
fn merge_and_projection_cover_all_arrival_orders_and_tiers() {
    let neighbors = vec![3];
    let routes = vec!["service".to_owned()];
    let endpoints = vec!["tcp://example.com:9000".to_owned()];
    let names_bytes = b"\x00\xffnode-alpha\x01\xfe".to_vec();

    let legacy_bytes = encode_lsa(7, 1, 2, &neighbors, &routes);
    let ep_only_bytes =
        encode_lsa_with_endpoints(7, 1, 2, &neighbors, &routes, &endpoints).unwrap();
    let nm_only = ExtendedLsaData {
        base: LsaData {
            origin: 7,
            incarnation: 1,
            seq: 2,
            neighbors: neighbors.clone(),
            routes: routes.clone(),
            endpoints: Vec::new(),
        },
        names_record: Some(names_bytes.clone()),
    };
    let nm_only_bytes = encode_extended_lsa(&nm_only).unwrap();
    let ep_and_nm = ExtendedLsaData {
        base: LsaData {
            origin: 7,
            incarnation: 1,
            seq: 2,
            neighbors: neighbors.clone(),
            routes: routes.clone(),
            endpoints: endpoints.clone(),
        },
        names_record: Some(names_bytes.clone()),
    };
    let ep_and_nm_bytes = encode_extended_lsa(&ep_and_nm).unwrap();

    // Arrival order 1: EP first, then NM at equal version.
    let ep_entry = LsaEntry {
        origin: 7,
        incarnation: 1,
        seq: 2,
        neighbors: neighbors.clone(),
        routes: routes.clone(),
        endpoints: endpoints.clone(),
        names_record: None,
        raw_payload: ep_only_bytes.clone(),
    };
    let merged_ep_then_nm = merge_extended_lsa(
        &ep_entry.to_extended_lsa(),
        &decode_extended_lsa(&nm_only_bytes).unwrap(),
    )
    .unwrap();
    assert_eq!(merged_ep_then_nm, ep_and_nm);
    assert_eq!(
        encode_extended_lsa(&merged_ep_then_nm).unwrap(),
        ep_and_nm_bytes
    );

    // Arrival order 2: NM first, then EP at equal version.
    let nm_entry = LsaEntry {
        origin: 7,
        incarnation: 1,
        seq: 2,
        neighbors: neighbors.clone(),
        routes: routes.clone(),
        endpoints: Vec::new(),
        names_record: Some(names_bytes.clone()),
        raw_payload: nm_only_bytes,
    };
    let merged_nm_then_ep = merge_extended_lsa(
        &nm_entry.to_extended_lsa(),
        &decode_extended_lsa(&ep_only_bytes).unwrap(),
    )
    .unwrap();
    assert_eq!(merged_nm_then_ep, ep_and_nm);
    assert_eq!(
        encode_extended_lsa(&merged_nm_then_ep).unwrap(),
        ep_and_nm_bytes
    );

    // Arrival order 3: legacy first, then EP+NM at equal version.
    let legacy_entry = LsaEntry {
        origin: 7,
        incarnation: 1,
        seq: 2,
        neighbors: neighbors.clone(),
        routes: routes.clone(),
        endpoints: Vec::new(),
        names_record: None,
        raw_payload: legacy_bytes.clone(),
    };
    let merged_legacy_then_full =
        merge_extended_lsa(&legacy_entry.to_extended_lsa(), &ep_and_nm).unwrap();
    assert_eq!(merged_legacy_then_full, ep_and_nm);

    // Full stored entry projections across all capability combinations.
    let full_entry = LsaEntry {
        origin: 7,
        incarnation: 1,
        seq: 2,
        neighbors: neighbors.clone(),
        routes: routes.clone(),
        endpoints,
        names_record: Some(names_bytes),
        raw_payload: ep_and_nm_bytes.clone(),
    };
    assert_eq!(
        lsa_payload_for_peer(&full_entry, false, false),
        legacy_bytes
    );
    assert_eq!(lsa_payload_for_peer(&full_entry, false, true), legacy_bytes);
    assert_eq!(
        lsa_payload_for_peer(&full_entry, true, false),
        ep_only_bytes
    );
    assert_eq!(
        lsa_payload_for_peer(&full_entry, true, true),
        ep_and_nm_bytes
    );

    // Duplicate / no-op equal-version, downgrade, and conflict rejection.
    assert!(merge_extended_lsa(&full_entry.to_extended_lsa(), &ep_and_nm).is_none());
    assert!(
        merge_extended_lsa(
            &full_entry.to_extended_lsa(),
            &decode_extended_lsa(&legacy_bytes).unwrap()
        )
        .is_none()
    );
    let mut conflicting_nm = ep_and_nm.clone();
    conflicting_nm.names_record = Some(b"other-name".to_vec());
    assert!(merge_extended_lsa(&nm_entry.to_extended_lsa(), &conflicting_nm).is_none());

    let mut conflicting_ep = ep_and_nm.clone();
    conflicting_ep.base.endpoints = vec!["tcp://example.com:9001".to_owned()];
    assert!(merge_extended_lsa(&ep_entry.to_extended_lsa(), &conflicting_ep).is_none());

    let mut conflicting_routes = ep_and_nm.clone();
    conflicting_routes.base.routes = vec!["other".to_owned()];
    assert!(merge_extended_lsa(&legacy_entry.to_extended_lsa(), &conflicting_routes).is_none());

    let mut older_ver = ep_and_nm;
    older_ver.base.seq = 1;
    assert!(merge_extended_lsa(&full_entry.to_extended_lsa(), &older_ver).is_none());

    // Ensure helper builds an LSA frame with expected kind.
    assert_eq!(
        lsa_frame(legacy_bytes).payload.len(),
        encode_lsa(7, 1, 2, &neighbors, &routes).len()
    );
}

#[cfg(unix)]
mod raw_peer_helpers {
    use faber_channel_wire::protocol::{
        FrameDecoder, FrameKind, RawFrame, Value, decode_value, encode_raw_frame,
    };
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    pub(super) fn send(stream: &mut UnixStream, frame: &RawFrame) {
        let mut bytes = Vec::new();
        encode_raw_frame(frame, &mut bytes).unwrap();
        stream.write_all(&bytes).unwrap();
    }

    pub(super) fn frame(kind: FrameKind, payload: Vec<u8>, seq: u32) -> RawFrame {
        RawFrame {
            kind,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq,
            deadline_ms: 0,
            route: String::new(),
            payload,
        }
    }

    pub(super) fn send_hello(
        stream: &mut UnixStream,
        node_id: u16,
        lsa_endpoints: bool,
        lsa_names: bool,
    ) {
        let mut hello = vec![
            ("kind".to_owned(), Value::Str("mesh".to_owned())),
            ("node_id".to_owned(), Value::Int(i64::from(node_id))),
        ];
        if lsa_endpoints {
            hello.push(("lsa_endpoints".to_owned(), Value::Int(1)));
        }
        if lsa_names {
            hello.push(("lsa_names".to_owned(), Value::Int(1)));
        }
        send(
            stream,
            &RawFrame::with_value(FrameKind::Hello, 0, 1, 0, 0, "", &Value::Map(hello)),
        );
    }

    pub(super) fn read_until_hello(stream: &mut UnixStream, decoder: &mut FrameDecoder) -> Value {
        let mut bytes = [0u8; 8192];
        loop {
            while let Some(packet) = decoder.next_frame().unwrap() {
                if packet.kind == FrameKind::Hello {
                    return decode_value(&packet.payload).unwrap();
                }
            }
            let n = stream.read(&mut bytes).unwrap();
            assert!(n > 0);
            decoder.push(&bytes[..n]);
        }
    }

    pub(super) fn barrier(
        stream: &mut UnixStream,
        decoder: &mut FrameDecoder,
        seq: u32,
    ) -> Vec<RawFrame> {
        send(stream, &frame(FrameKind::Ping, Vec::new(), seq));
        let mut result = Vec::new();
        let mut bytes = [0u8; 8192];
        loop {
            while let Some(packet) = decoder.next_frame().unwrap() {
                if packet.kind == FrameKind::Pong && packet.seq == seq {
                    return result;
                }
                result.push(packet);
            }
            let n = stream.read(&mut bytes).unwrap();
            assert!(n > 0);
            decoder.push(&bytes[..n]);
        }
    }

    pub(super) fn configure_stream(stream: &UnixStream) {
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
    }
}

#[cfg(unix)]
#[test]
fn raw_peers_negotiate_hello_and_dbd_both_directions() {
    use crate::TEST_LOCK;
    use crate::channel::transport::ResolvedEndpoint;
    use crate::mesh::node::spawn_node_instance;
    use crate::mesh::types::NodeCmd;
    use faber_channel_wire::protocol::{FrameDecoder, FrameKind};
    use raw_peer_helpers::{barrier, configure_stream, frame, read_until_hello, send, send_hello};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::sync::mpsc;

    #[derive(Clone, Copy)]
    enum Tier {
        Legacy,
        NamesWithoutEndpoints,
        EndpointsOnly,
        EndpointsAndNames,
    }

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::Builder::new()
        .prefix("mesh-compat-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("node.sock").to_string_lossy().into_owned();
    let node = spawn_node_instance(
        10,
        ResolvedEndpoint::Unix(sock.clone()),
        vec!["service".to_owned()],
        None,
        None,
    )
    .unwrap();
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::SetEndpoints {
        endpoints: vec!["tcp://example.com:9000".to_owned()],
        tx
    }));
    assert!(rx.recv().unwrap());

    // Keep an extra name-aware observer connected to verify unsolicited LSAs are never flooded.
    let (tx, rx) = mpsc::channel();
    assert!(
        node.send_cmd(NodeCmd::AddLink {
            peer_id: 9,
            target: ResolvedEndpoint::Unix(
                dir.path()
                    .join("unused-obs.sock")
                    .to_string_lossy()
                    .into_owned()
            ),
            tls: None,
            headers: Vec::new(),
            tx,
        })
    );
    assert!(rx.recv().unwrap().unwrap());
    let mut obs_stream = UnixStream::connect(&sock).unwrap();
    configure_stream(&obs_stream);
    let mut obs_dec = FrameDecoder::default();
    send_hello(&mut obs_stream, 9, true, true);
    let obs_hello = read_until_hello(&mut obs_stream, &mut obs_dec);
    assert_eq!(obs_hello.get_i64("lsa_endpoints"), Some(1));
    assert_eq!(obs_hello.get_i64("lsa_names"), Some(1));
    let _ = barrier(&mut obs_stream, &mut obs_dec, 1);

    let mut bogus_origin = 90u16;
    for outbound in [false, true] {
        let peer_id = if outbound { 20u16 } else { 2u16 };
        for tier in [
            Tier::Legacy,
            Tier::NamesWithoutEndpoints,
            Tier::EndpointsOnly,
            Tier::EndpointsAndNames,
        ] {
            let (hello_ep, hello_nm) = match tier {
                Tier::Legacy => (false, false),
                Tier::NamesWithoutEndpoints => (false, true),
                Tier::EndpointsOnly => (true, false),
                Tier::EndpointsAndNames => (true, true),
            };
            let effective_ep = hello_ep;
            let effective_nm = hello_ep && hello_nm;

            let (mut stream, mut decoder) = if outbound {
                let peer_sock = dir
                    .path()
                    .join(format!("peer-out-{bogus_origin}.sock"))
                    .to_string_lossy()
                    .into_owned();
                let listener = UnixListener::bind(&peer_sock).unwrap();
                let (tx, rx) = mpsc::channel();
                assert!(node.send_cmd(NodeCmd::AddLink {
                    peer_id,
                    target: ResolvedEndpoint::Unix(peer_sock),
                    tls: None,
                    headers: Vec::new(),
                    tx,
                }));
                assert!(rx.recv().unwrap().unwrap());
                let (mut stream, _) = listener.accept().unwrap();
                configure_stream(&stream);
                let mut decoder = FrameDecoder::default();
                let node_hello = read_until_hello(&mut stream, &mut decoder);
                assert_eq!(node_hello.get_i64("node_id"), Some(10));
                assert_eq!(node_hello.get_i64("lsa_endpoints"), Some(1));
                assert_eq!(node_hello.get_i64("lsa_names"), Some(1));
                send_hello(&mut stream, peer_id, hello_ep, hello_nm);
                (stream, decoder)
            } else {
                let peer_sock = dir
                    .path()
                    .join(format!("peer-in-{bogus_origin}.sock"))
                    .to_string_lossy()
                    .into_owned();
                let (tx, rx) = mpsc::channel();
                assert!(node.send_cmd(NodeCmd::AddLink {
                    peer_id,
                    target: ResolvedEndpoint::Unix(peer_sock),
                    tls: None,
                    headers: Vec::new(),
                    tx,
                }));
                assert!(rx.recv().unwrap().unwrap());
                let mut stream = UnixStream::connect(&sock).unwrap();
                configure_stream(&stream);
                let mut decoder = FrameDecoder::default();
                send_hello(&mut stream, peer_id, hello_ep, hello_nm);
                let node_hello = read_until_hello(&mut stream, &mut decoder);
                assert_eq!(node_hello.get_i64("node_id"), Some(10));
                assert_eq!(node_hello.get_i64("lsa_endpoints"), Some(1));
                assert_eq!(node_hello.get_i64("lsa_names"), Some(1));
                (stream, decoder)
            };

            let mut frames = barrier(&mut stream, &mut decoder, 1);
            let (tx, rx) = mpsc::channel();
            assert!(node.send_cmd(NodeCmd::Endpoints { tx }));
            let _ = rx.recv().unwrap();
            frames.extend(barrier(&mut stream, &mut decoder, 2));
            let _ = barrier(&mut obs_stream, &mut obs_dec, u32::from(bogus_origin));

            let lsa = frames
                .iter()
                .filter(|f| f.kind == FrameKind::Lsa)
                .filter_map(|f| decode_extended_lsa(&f.payload))
                .filter(|l| l.base.origin == 10)
                .max_by_key(|l| (l.base.incarnation, l.base.seq))
                .unwrap();
            assert_eq!(lsa.base.routes, vec!["service"]);
            assert_eq!(!lsa.base.endpoints.is_empty(), effective_ep);
            assert!(lsa.names_record.is_none());

            // Unsolicited trailers in LSA must be rejected according to negotiated capability.
            bogus_origin += 1;
            if !effective_ep {
                let bad_ep_lsa = encode_lsa_with_endpoints(
                    bogus_origin,
                    1,
                    1,
                    &[peer_id],
                    &["bad.ep".to_owned()],
                    &["tcp://127.0.0.1:9991".to_owned()],
                )
                .unwrap();
                send(&mut stream, &frame(FrameKind::Lsa, bad_ep_lsa, 0));
            }
            if !effective_nm {
                let bad_nm_lsa = encode_extended_lsa(&ExtendedLsaData {
                    base: LsaData {
                        origin: bogus_origin + 100,
                        incarnation: 1,
                        seq: 1,
                        neighbors: vec![peer_id],
                        routes: vec!["bad.nm".to_owned()],
                        endpoints: Vec::new(),
                    },
                    names_record: Some(b"unsolicited-nm".to_vec()),
                })
                .unwrap();
                send(&mut stream, &frame(FrameKind::Lsa, bad_nm_lsa, 0));
            }
            let _ = barrier(&mut stream, &mut decoder, 3);
            let obs_frames = barrier(
                &mut obs_stream,
                &mut obs_dec,
                1000 + u32::from(bogus_origin),
            );
            assert!(
                !obs_frames.iter().any(|f| {
                    f.kind == FrameKind::Lsa
                        && decode_extended_lsa(&f.payload).is_some_and(|l| {
                            l.base.origin == bogus_origin || l.base.origin == bogus_origin + 100
                        })
                }),
                "unsolicited extended LSA leaked into LSDB/flooding"
            );

            // Unsolicited DBD bitmaps must be rejected.
            if !effective_ep {
                let bad_ep_dbd = project_extended_dbd(
                    &[ExtendedDbdEntry {
                        origin: 999,
                        incarnation: 1,
                        seq: 1,
                        has_endpoints: true,
                        has_names: false,
                    }],
                    true,
                    false,
                );
                send(&mut stream, &frame(FrameKind::Dbd, bad_ep_dbd, 0));
                let rejected = barrier(&mut stream, &mut decoder, 4);
                assert!(!rejected.iter().any(|f| f.kind == FrameKind::Lsa));
            }
            if !effective_nm {
                let bad_nm_dbd = project_extended_dbd(
                    &[ExtendedDbdEntry {
                        origin: 999,
                        incarnation: 1,
                        seq: 1,
                        has_endpoints: false,
                        has_names: true,
                    }],
                    true,
                    true,
                );
                send(&mut stream, &frame(FrameKind::Dbd, bad_nm_dbd, 0));
                let rejected = barrier(&mut stream, &mut decoder, 5);
                assert!(!rejected.iter().any(|f| f.kind == FrameKind::Lsa));
            }

            // Valid DBD for the negotiated tier triggers expected replay.
            let valid_dbd = match (effective_ep, effective_nm) {
                (false, _) => encode_dbd_summary(&[]),
                (true, false) => {
                    encode_endpoint_dbd(&[(10, lsa.base.incarnation, lsa.base.seq, false)])
                }
                (true, true) => project_extended_dbd(
                    &[ExtendedDbdEntry {
                        origin: 10,
                        incarnation: lsa.base.incarnation,
                        seq: lsa.base.seq,
                        has_endpoints: false,
                        has_names: false,
                    }],
                    true,
                    true,
                ),
            };
            send(&mut stream, &frame(FrameKind::Dbd, valid_dbd, 0));
            let response = barrier(&mut stream, &mut decoder, 6);
            let replay = response
                .iter()
                .filter(|f| f.kind == FrameKind::Lsa)
                .filter_map(|f| decode_extended_lsa(&f.payload))
                .find(|l| l.base.origin == 10)
                .unwrap();
            assert_eq!(replay.base.routes, vec!["service"]);
            assert_eq!(!replay.base.endpoints.is_empty(), effective_ep);
            assert!(replay.names_record.is_none());

            // Reporting full knowledge suppresses redundant LSA replay.
            if effective_ep {
                let up_to_date = if effective_nm {
                    project_extended_dbd(
                        &[ExtendedDbdEntry {
                            origin: 10,
                            incarnation: lsa.base.incarnation,
                            seq: lsa.base.seq,
                            has_endpoints: true,
                            has_names: true,
                        }],
                        true,
                        true,
                    )
                } else {
                    encode_endpoint_dbd(&[(10, lsa.base.incarnation, lsa.base.seq, true)])
                };
                send(&mut stream, &frame(FrameKind::Dbd, up_to_date, 0));
                let response = barrier(&mut stream, &mut decoder, 7);
                assert!(!response.iter().any(|f| f.kind == FrameKind::Lsa));
            }

            let (tx, rx) = mpsc::channel();
            assert!(node.send_cmd(NodeCmd::DropLink { peer_id, tx }));
            assert!(rx.recv().unwrap());
        }
    }
    node.stop();
}

#[cfg(unix)]
#[test]
fn raw_peers_forward_opaque_names_and_resync_dbd() {
    use crate::TEST_LOCK;
    use crate::channel::transport::ResolvedEndpoint;
    use crate::mesh::node::spawn_node_instance;
    use crate::mesh::types::NodeCmd;
    use faber_channel_wire::protocol::{FrameDecoder, FrameKind, Value};
    use raw_peer_helpers::{barrier, configure_stream, frame, read_until_hello, send, send_hello};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::sync::mpsc;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::Builder::new()
        .prefix("mesh-names-fwd-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("node.sock").to_string_lossy().into_owned();
    let node = spawn_node_instance(
        10,
        ResolvedEndpoint::Unix(sock.clone()),
        Vec::new(),
        None,
        None,
    )
    .unwrap();

    // Peer A (id=20 > 10): outbound dial from native node, name-aware.
    let peer_a_sock = dir
        .path()
        .join("peer-a.sock")
        .to_string_lossy()
        .into_owned();
    let peer_a_listener = UnixListener::bind(&peer_a_sock).unwrap();
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::AddLink {
        peer_id: 20,
        target: ResolvedEndpoint::Unix(peer_a_sock),
        tls: None,
        headers: Vec::new(),
        tx,
    }));
    assert!(rx.recv().unwrap().unwrap());
    let (mut peer_a, _) = peer_a_listener.accept().unwrap();
    configure_stream(&peer_a);
    let mut dec_a = FrameDecoder::default();
    let hello_for_a = read_until_hello(&mut peer_a, &mut dec_a);
    assert_eq!(hello_for_a.get_i64("lsa_names"), Some(1));
    send_hello(&mut peer_a, 20, true, true);
    let _ = barrier(&mut peer_a, &mut dec_a, 1);

    // Connect Peer B (name-aware), Peer C (endpoint-only), Peer D (legacy) inbound.
    let connect_inbound = |peer_id: u16, ep: bool, nm: bool| {
        let (tx, rx) = mpsc::channel();
        assert!(
            node.send_cmd(NodeCmd::AddLink {
                peer_id,
                target: ResolvedEndpoint::Unix(
                    dir.path()
                        .join(format!("unused-{peer_id}.sock"))
                        .to_string_lossy()
                        .into_owned()
                ),
                tls: None,
                headers: Vec::new(),
                tx,
            })
        );
        assert!(rx.recv().unwrap().unwrap());
        let mut s = UnixStream::connect(&sock).unwrap();
        configure_stream(&s);
        let mut d = FrameDecoder::default();
        send_hello(&mut s, peer_id, ep, nm);
        let _ = read_until_hello(&mut s, &mut d);
        let _ = barrier(&mut s, &mut d, 1);
        (s, d)
    };
    let (mut peer_b, mut dec_b) = connect_inbound(2, true, true);
    let (mut peer_c, mut dec_c) = connect_inbound(3, true, false);
    let (mut peer_d, mut dec_d) = connect_inbound(4, false, false);

    // Flush node 10's LSA so SPF sees symmetric adjacency 10 <-> 20.
    let peer_a_lsa = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 20,
            incarnation: 1,
            seq: 1,
            neighbors: vec![10, 77],
            routes: Vec::new(),
            endpoints: Vec::new(),
        },
        names_record: None,
    })
    .unwrap();
    send(&mut peer_a, &frame(FrameKind::Lsa, peer_a_lsa, 0));

    // Peer A injects origin 77 with endpoints + opaque binary NM record.
    let opaque_nm = b"\x00\xffmachine-alpha\x01\xfe\x80\x02label".to_vec();
    let remote_lsa = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 77,
            incarnation: 3,
            seq: 4,
            neighbors: vec![20],
            routes: vec!["svc.names".to_owned()],
            endpoints: vec!["tcp://127.0.0.1:4100".to_owned()],
        },
        names_record: Some(opaque_nm.clone()),
    })
    .unwrap();
    send(&mut peer_a, &frame(FrameKind::Lsa, remote_lsa, 0));
    let _ = barrier(&mut peer_a, &mut dec_a, 2);

    // Verify projections sent to Peer B (EP+NM), Peer C (EP-only), and Peer D (base-only).
    let frames_b = barrier(&mut peer_b, &mut dec_b, 2);
    let lsa_b = frames_b
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 77)
        .unwrap();
    assert_eq!(lsa_b.base.endpoints, vec!["tcp://127.0.0.1:4100"]);
    assert_eq!(lsa_b.names_record.as_deref(), Some(opaque_nm.as_slice()));

    let frames_c = barrier(&mut peer_c, &mut dec_c, 2);
    let lsa_c = frames_c
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 77)
        .unwrap();
    assert_eq!(lsa_c.base.endpoints, vec!["tcp://127.0.0.1:4100"]);
    assert!(lsa_c.names_record.is_none());

    let frames_d = barrier(&mut peer_d, &mut dec_d, 2);
    let lsa_d = frames_d
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 77)
        .unwrap();
    assert!(lsa_d.base.endpoints.is_empty());
    assert!(lsa_d.names_record.is_none());

    // Verify routes and endpoints never include names_record bytes or labels.
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Endpoints { tx }));
    let endpoints_val = rx.recv().unwrap();
    let Value::List(ep_rows) = endpoints_val else {
        panic!("expected endpoint list");
    };
    assert_eq!(ep_rows.len(), 1);
    assert_eq!(ep_rows[0].get_i64("node_id"), Some(77));
    assert_eq!(ep_rows[0].get_str("endpoint"), Some("tcp://127.0.0.1:4100"));

    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Routes { tx }));
    let routes_val = rx.recv().unwrap();
    let Value::List(route_rows) = routes_val.get("routes").unwrap().clone() else {
        panic!("expected routes list");
    };
    assert_eq!(route_rows.len(), 1);
    assert_eq!(route_rows[0].get_str("route"), Some("svc.names"));
    assert_eq!(route_rows[0].get_i64("origin"), Some(77));

    // Late-joining name-aware Peer E receives DBD with has_names=true and can resync NM.
    let (tx, rx) = mpsc::channel();
    assert!(
        node.send_cmd(NodeCmd::AddLink {
            peer_id: 5,
            target: ResolvedEndpoint::Unix(
                dir.path()
                    .join("unused-5.sock")
                    .to_string_lossy()
                    .into_owned()
            ),
            tls: None,
            headers: Vec::new(),
            tx,
        })
    );
    assert!(rx.recv().unwrap().unwrap());
    let mut peer_e = UnixStream::connect(&sock).unwrap();
    configure_stream(&peer_e);
    let mut dec_e = FrameDecoder::default();
    send_hello(&mut peer_e, 5, true, true);
    let _ = read_until_hello(&mut peer_e, &mut dec_e);
    let mut e_frames = barrier(&mut peer_e, &mut dec_e, 1);
    let (tx, rx) = mpsc::channel();
    assert!(node.send_cmd(NodeCmd::Endpoints { tx }));
    let _ = rx.recv().unwrap();
    e_frames.extend(barrier(&mut peer_e, &mut dec_e, 2));
    let dbd_frame = e_frames.iter().find(|f| f.kind == FrameKind::Dbd).unwrap();
    let dbd_entries = decode_extended_dbd(&dbd_frame.payload).unwrap();
    let entry_77 = dbd_entries.iter().find(|e| e.origin == 77).unwrap();
    assert!(entry_77.has_endpoints);
    assert!(entry_77.has_names);

    let lsa_10 = e_frames
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .filter(|l| l.base.origin == 10)
        .max_by_key(|l| (l.base.incarnation, l.base.seq))
        .unwrap();
    let entry_10 = ExtendedDbdEntry {
        origin: 10,
        incarnation: lsa_10.base.incarnation,
        seq: lsa_10.base.seq,
        has_endpoints: !lsa_10.base.endpoints.is_empty(),
        has_names: lsa_10.names_record.is_some(),
    };
    let entry_20 = dbd_entries.iter().find(|e| e.origin == 20).unwrap();

    // Reporting has_names=false at equal version triggers replay with exact NM bytes.
    let resync_dbd = project_extended_dbd(
        &[
            entry_10,
            *entry_20,
            ExtendedDbdEntry {
                origin: 77,
                incarnation: 3,
                seq: 4,
                has_endpoints: true,
                has_names: false,
            },
        ],
        true,
        true,
    );
    send(&mut peer_e, &frame(FrameKind::Dbd, resync_dbd, 0));
    let resync_frames = barrier(&mut peer_e, &mut dec_e, 3);
    let replayed_77 = resync_frames
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 77)
        .unwrap();
    assert_eq!(replayed_77.base.endpoints, vec!["tcp://127.0.0.1:4100"]);
    assert_eq!(
        replayed_77.names_record.as_deref(),
        Some(opaque_nm.as_slice())
    );

    // Reporting has_endpoints=true, has_names=true suppresses redundant LSA.
    let complete_dbd = project_extended_dbd(&[entry_10, *entry_20, *entry_77], true, true);
    send(&mut peer_e, &frame(FrameKind::Dbd, complete_dbd, 0));
    let quiet = barrier(&mut peer_e, &mut dec_e, 4);
    assert!(!quiet.iter().any(|f| f.kind == FrameKind::Lsa));

    node.stop();
}

#[cfg(unix)]
#[test]
fn raw_peers_merge_equal_version_enrichment_both_orders_and_reset_on_reconnect() {
    use crate::TEST_LOCK;
    use crate::channel::transport::ResolvedEndpoint;
    use crate::mesh::node::spawn_node_instance;
    use crate::mesh::types::NodeCmd;
    use faber_channel_wire::protocol::{FrameDecoder, FrameKind};
    use raw_peer_helpers::{barrier, configure_stream, frame, read_until_hello, send, send_hello};
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::Builder::new()
        .prefix("mesh-merge-live-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("node.sock").to_string_lossy().into_owned();
    let node = spawn_node_instance(
        10,
        ResolvedEndpoint::Unix(sock.clone()),
        Vec::new(),
        None,
        None,
    )
    .unwrap();

    let connect_peer = |peer_id: u16, ep: bool, nm: bool| {
        let (tx, rx) = mpsc::channel();
        assert!(
            node.send_cmd(NodeCmd::AddLink {
                peer_id,
                target: ResolvedEndpoint::Unix(
                    dir.path()
                        .join(format!("unused-{peer_id}.sock"))
                        .to_string_lossy()
                        .into_owned()
                ),
                tls: None,
                headers: Vec::new(),
                tx,
            })
        );
        assert!(rx.recv().unwrap().unwrap());
        let mut s = UnixStream::connect(&sock).unwrap();
        configure_stream(&s);
        let mut d = FrameDecoder::default();
        send_hello(&mut s, peer_id, ep, nm);
        let _ = read_until_hello(&mut s, &mut d);
        let _ = barrier(&mut s, &mut d, 1);
        (s, d)
    };

    let (mut peer_nm, mut dec_nm) = connect_peer(2, true, true);
    let (mut peer_ep, mut dec_ep) = connect_peer(3, true, false);
    let (mut peer_obs, mut dec_obs) = connect_peer(4, true, true);

    // Order 1: EP-only first, then NM-only at equal version (1, 5) for origin 80.
    let nm1 = b"\x01alpha-bytes\xff".to_vec();
    let lsa80_ep = encode_lsa_with_endpoints(
        80,
        1,
        5,
        &[2, 3],
        &["svc.80".to_owned()],
        &["tcp://127.0.0.1:5001".to_owned()],
    )
    .unwrap();
    send(&mut peer_ep, &frame(FrameKind::Lsa, lsa80_ep, 0));
    let _ = barrier(&mut peer_ep, &mut dec_ep, 2);
    let obs_step1 = barrier(&mut peer_obs, &mut dec_obs, 2);
    let lsa80_obs1 = obs_step1
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 80)
        .unwrap();
    assert_eq!(lsa80_obs1.base.endpoints, vec!["tcp://127.0.0.1:5001"]);
    assert!(lsa80_obs1.names_record.is_none());

    let lsa80_nm = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 80,
            incarnation: 1,
            seq: 5,
            neighbors: vec![3, 2],
            routes: vec!["svc.80".to_owned()],
            endpoints: Vec::new(),
        },
        names_record: Some(nm1.clone()),
    })
    .unwrap();
    send(&mut peer_nm, &frame(FrameKind::Lsa, lsa80_nm, 0));
    let _ = barrier(&mut peer_nm, &mut dec_nm, 2);
    let obs_step2 = barrier(&mut peer_obs, &mut dec_obs, 3);
    let lsa80_obs2 = obs_step2
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 80)
        .unwrap();
    assert_eq!(lsa80_obs2.base.endpoints, vec!["tcp://127.0.0.1:5001"]);
    assert_eq!(lsa80_obs2.names_record.as_deref(), Some(nm1.as_slice()));

    // Order 2: NM-only first, then EP-only at equal version (1, 6) for origin 81.
    let nm2 = b"\x02beta-bytes\x00".to_vec();
    let lsa81_nm = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 81,
            incarnation: 1,
            seq: 6,
            neighbors: vec![2],
            routes: vec!["svc.81".to_owned()],
            endpoints: Vec::new(),
        },
        names_record: Some(nm2.clone()),
    })
    .unwrap();
    send(&mut peer_nm, &frame(FrameKind::Lsa, lsa81_nm, 0));
    let _ = barrier(&mut peer_nm, &mut dec_nm, 3);
    let obs_step3 = barrier(&mut peer_obs, &mut dec_obs, 4);
    let lsa81_obs1 = obs_step3
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 81)
        .unwrap();
    assert!(lsa81_obs1.base.endpoints.is_empty());
    assert_eq!(lsa81_obs1.names_record.as_deref(), Some(nm2.as_slice()));

    let lsa81_ep = encode_lsa_with_endpoints(
        81,
        1,
        6,
        &[2],
        &["svc.81".to_owned()],
        &["tcp://127.0.0.1:5002".to_owned()],
    )
    .unwrap();
    send(&mut peer_ep, &frame(FrameKind::Lsa, lsa81_ep, 0));
    let _ = barrier(&mut peer_ep, &mut dec_ep, 3);
    let obs_step4 = barrier(&mut peer_obs, &mut dec_obs, 5);
    let lsa81_obs2 = obs_step4
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 81)
        .unwrap();
    assert_eq!(lsa81_obs2.base.endpoints, vec!["tcp://127.0.0.1:5002"]);
    assert_eq!(lsa81_obs2.names_record.as_deref(), Some(nm2.as_slice()));

    // Late joiner receives merged EP+NM for both 80 and 81 via DBD resync.
    let (mut peer_late, mut dec_late) = connect_peer(5, true, true);
    send(
        &mut peer_late,
        &frame(FrameKind::Dbd, project_extended_dbd(&[], true, true), 0),
    );
    let late_frames = barrier(&mut peer_late, &mut dec_late, 2);
    let late_80 = late_frames
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 80)
        .unwrap();
    assert_eq!(late_80.base.endpoints, vec!["tcp://127.0.0.1:5001"]);
    assert_eq!(late_80.names_record.as_deref(), Some(nm1.as_slice()));
    let late_81 = late_frames
        .iter()
        .filter(|f| f.kind == FrameKind::Lsa)
        .filter_map(|f| decode_extended_lsa(&f.payload))
        .find(|l| l.base.origin == 81)
        .unwrap();
    assert_eq!(late_81.base.endpoints, vec!["tcp://127.0.0.1:5002"]);
    assert_eq!(late_81.names_record.as_deref(), Some(nm2.as_slice()));

    // Reconnect peer_id=2 downgraded to EP-only: fresh NodeConn resets lsa_names=false.
    drop(peer_nm);
    let mut peer_nm_downgraded = UnixStream::connect(&sock).unwrap();
    configure_stream(&peer_nm_downgraded);
    let mut dec_downgraded = FrameDecoder::default();
    send_hello(&mut peer_nm_downgraded, 2, true, false);
    let _ = read_until_hello(&mut peer_nm_downgraded, &mut dec_downgraded);
    let _ = barrier(&mut peer_nm_downgraded, &mut dec_downgraded, 1);

    let lsa82_nm = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 82,
            incarnation: 1,
            seq: 1,
            neighbors: vec![2],
            routes: vec!["svc.82".to_owned()],
            endpoints: Vec::new(),
        },
        names_record: Some(b"rejected-after-downgrade".to_vec()),
    })
    .unwrap();
    send(&mut peer_nm_downgraded, &frame(FrameKind::Lsa, lsa82_nm, 0));
    let _ = barrier(&mut peer_nm_downgraded, &mut dec_downgraded, 2);
    let obs_after_downgrade = barrier(&mut peer_obs, &mut dec_obs, 6);
    assert!(
        !obs_after_downgrade.iter().any(|f| f.kind == FrameKind::Lsa
            && decode_extended_lsa(&f.payload).is_some_and(|l| l.base.origin == 82)),
        "downgraded reconnect must not retain prior lsa_names capability"
    );

    node.stop();
}

#[cfg(unix)]
mod relay_name_boundary_tests {
    use crate::TEST_LOCK;
    use crate::channel::transport::{ResolvedEndpoint, TransportStream, resolve_endpoint};
    use crate::mesh::names::auth::NameTrustConfig;
    use crate::mesh::names::resolve::{ResolveError, ResolvedMachine};
    use crate::mesh::node::{NodeState, current_wall_ms, spawn_node_instance};
    use crate::mesh::tests::{find_route_entry, query_routes};
    use crate::mesh::types::{NodeCmd, NodeConn, NodeConnRole, NodeHandle};
    use crate::tcp::mdns::{active_handle_count, system_load_count};
    use faber_channel_wire::relay::{Action, ConnectionId, Relay};
    use ring::rand::{SecureRandom, SystemRandom};
    use ring::signature::{self, KeyPair};
    use std::collections::BTreeMap;
    use std::io::{self, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    struct TestKeyring {
        scope_id: String,
        epoch: u64,
        directory_key: [u8; 32],
        seeds: BTreeMap<u16, [u8; 32]>,
        pins: BTreeMap<u16, [u8; 32]>,
    }

    fn random_32() -> Result<[u8; 32], String> {
        let mut out = [0u8; 32];
        SystemRandom::new()
            .fill(&mut out)
            .map_err(|_| "system RNG failed".to_owned())?;
        Ok(out)
    }

    fn random_nonzero_32() -> Result<[u8; 32], String> {
        for _ in 0..16 {
            let candidate = random_32()?;
            if candidate.iter().any(|&b| b != 0) {
                return Ok(candidate);
            }
        }
        Err("failed to generate nonzero 32-byte key".to_owned())
    }

    impl TestKeyring {
        fn new(scope_id: &str, epoch: u64, origins: &[u16]) -> Result<Self, String> {
            let directory_key = random_nonzero_32()?;
            let mut seeds = BTreeMap::new();
            let mut pins = BTreeMap::new();
            for &origin in origins {
                let seed = random_32()?;
                let kp = signature::Ed25519KeyPair::from_seed_unchecked(&seed)
                    .map_err(|_| "invalid generated Ed25519 seed".to_owned())?;
                let pubkey: [u8; 32] = kp
                    .public_key()
                    .as_ref()
                    .try_into()
                    .map_err(|_| "unexpected Ed25519 public key length".to_owned())?;
                seeds.insert(origin, seed);
                pins.insert(origin, pubkey);
            }
            Ok(Self {
                scope_id: scope_id.to_owned(),
                epoch,
                directory_key,
                seeds,
                pins,
            })
        }

        fn config_for(&self, origin: u16) -> Result<NameTrustConfig, String> {
            let signing_seed = *self
                .seeds
                .get(&origin)
                .ok_or_else(|| format!("missing seed for origin {origin}"))?;
            Ok(NameTrustConfig {
                scope_id: self.scope_id.clone(),
                epoch: self.epoch,
                local_origin: origin,
                signing_seed,
                directory_key: self.directory_key,
                pins: self.pins.clone(),
            })
        }
    }

    struct BridgedNode {
        node_id: u16,
        state: NodeState,
        cid: u64,
        relay_conn: ConnectionId,
        remote: UnixStream,
        connected: bool,
    }

    fn spawn_bridged_node(
        dir: &tempfile::TempDir,
        node_id: u16,
        slot: u64,
        relay: &mut Relay,
    ) -> Result<BridgedNode, String> {
        let sock = dir
            .path()
            .join(format!("node-{node_id}.sock"))
            .to_string_lossy()
            .into_owned();
        let mut state = NodeState::new_for_test(node_id, &ResolvedEndpoint::Unix(sock))
            .map_err(|e| format!("NodeState::new_for_test({node_id}): {e}"))?;
        let (local, remote) =
            UnixStream::pair().map_err(|e| format!("UnixStream::pair({node_id}): {e}"))?;
        local
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking local({node_id}): {e}"))?;
        remote
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking remote({node_id}): {e}"))?;
        let cid = state.next_conn_id;
        state.next_conn_id = state.next_conn_id.saturating_add(1);
        state
            .reactor
            .add_read(std::os::unix::io::AsRawFd::as_raw_fd(&local), cid)
            .map_err(|e| format!("reactor add_read({node_id}): {e}"))?;
        let conn = NodeConn::new(
            cid,
            TransportStream::Unix(local),
            NodeConnRole::PendingAccept,
        );
        state.register_conn(conn);

        let relay_conn = ConnectionId {
            slot,
            generation: 1,
        };
        relay
            .connect(relay_conn, Some(node_id))
            .map_err(|e| format!("relay.connect({node_id}): {e:?}"))?;

        Ok(BridgedNode {
            node_id,
            state,
            cid,
            relay_conn,
            remote,
            connected: true,
        })
    }

    fn pump_mesh(
        relay: &mut Relay,
        nodes: &mut [BridgedNode],
        wire_trace: &mut Vec<u8>,
        now_mono: Instant,
        now_wall_ms: u64,
    ) -> Result<(), String> {
        let mut buf = [0u8; 16_384];
        for _ in 0..64 {
            let mut progressed = false;

            let actions = relay.take_actions();
            if !actions.is_empty() {
                progressed = true;
            }
            for action in actions {
                match action {
                    Action::Send { connection, bytes } => {
                        wire_trace.extend_from_slice(&bytes);
                        if let Some(node) = nodes
                            .iter_mut()
                            .find(|n| n.connected && n.relay_conn == connection)
                        {
                            node.remote
                                .write_all(&bytes)
                                .map_err(|e| format!("write to node {}: {e}", node.node_id))?;
                        }
                    }
                    Action::Close { connection } => {
                        if let Some(node) = nodes
                            .iter_mut()
                            .find(|n| n.connected && n.relay_conn == connection)
                        {
                            node.connected = false;
                            node.state.drop_conn(node.cid);
                        }
                    }
                }
            }

            for node in nodes.iter_mut() {
                if !node.connected {
                    continue;
                }
                node.state.read_conn(node.cid);
                node.state.drain_buffered_reads();
                node.state.drain_pending_drops();
                node.state.flush_ls_updates_at(true, now_mono, now_wall_ms);
                node.state.flush_conn(node.cid);

                loop {
                    match node.remote.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            progressed = true;
                            wire_trace.extend_from_slice(&buf[..n]);
                            relay
                                .input(node.relay_conn, &buf[..n])
                                .map_err(|e| format!("relay.input({}): {e:?}", node.node_id))?;
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                        Err(err) => {
                            return Err(format!("read from node {}: {err}", node.node_id));
                        }
                    }
                }
            }

            if !progressed {
                return Ok(());
            }
        }
        Err("relay bridge pump did not reach quiescence".to_owned())
    }

    fn assert_no_plaintext_substrings(
        haystack: &[u8],
        labels: &[&str],
        context: &str,
    ) -> Result<(), String> {
        for &label in labels {
            let needle = label.as_bytes();
            if !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle) {
                return Err(format!("plaintext label '{label}' leaked in {context}"));
            }
        }
        Ok(())
    }

    #[test]
    fn native_nodes_exchange_private_names_across_checkpointed_relay_without_plaintext_or_mdns()
    -> Result<(), String> {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let loads_before = system_load_count();
        let handles_before = active_handle_count();

        let dir = tempfile::Builder::new()
            .prefix("mesh-relay-names-")
            .tempdir_in("/tmp")
            .map_err(|e| format!("tempdir: {e}"))?;
        let now_mono = Instant::now();
        let now_wall_ms = current_wall_ms();

        let ring_a = TestKeyring::new("mesh-alpha", 1, &[10, 20, 30])?;
        let ring_b = TestKeyring::new("mesh-beta", 2, &[40, 50])?;

        let mut relay = Relay::new(1, 1);
        let mut wire_trace = Vec::new();

        let mut node_a = spawn_bridged_node(&dir, 10, 1, &mut relay)?;
        node_a
            .state
            .configure_names_at(ring_a.config_for(10)?, now_wall_ms)
            .map_err(|e| format!("configure node_a: {e}"))?;
        node_a
            .state
            .names
            .set(
                "worker-10",
                &["gpu-alpha".to_owned(), "render-10".to_owned()],
            )
            .map_err(|e| format!("set node_a names: {e}"))?;
        node_a.state.mark_my_lsa_dirty();

        let mut node_b = spawn_bridged_node(&dir, 20, 2, &mut relay)?;
        node_b
            .state
            .configure_names_at(ring_a.config_for(20)?, now_wall_ms)
            .map_err(|e| format!("configure node_b: {e}"))?;

        let mut nodes = vec![node_a, node_b];
        pump_mesh(
            &mut relay,
            &mut nodes,
            &mut wire_trace,
            now_mono,
            now_wall_ms,
        )?;

        let expected_a = ResolvedMachine {
            node_id: 10,
            incarnation: nodes[0].state.my_incarnation,
            primary: "worker-10".to_owned(),
            aliases: vec!["gpu-alpha".to_owned(), "render-10".to_owned()],
        };
        for label in ["worker-10", "gpu-alpha", "RENDER-10."] {
            let resolved = nodes[1]
                .state
                .resolve_name_at(label, now_mono, now_wall_ms)
                .map_err(|e| format!("node_b resolve '{label}' pre-checkpoint: {e}"))?;
            if resolved != expected_a {
                return Err(format!("unexpected resolution on node_b: {resolved:?}"));
            }
        }
        if nodes[1]
            .state
            .resolve_name_at("missing-host", now_mono, now_wall_ms)
            != Err(ResolveError::Missing)
        {
            return Err("expected Missing for unknown host on node_b".to_owned());
        }

        // Checkpoint the portable relay mid-flight and verify zero plaintext leakage.
        let ckpt_1 = relay
            .checkpoint()
            .map_err(|e| format!("relay checkpoint 1: {e}"))?;
        let secrets = [
            "worker-10",
            "gpu-alpha",
            "render-10",
            "late-30",
            "batch",
            "spool",
        ];
        assert_no_plaintext_substrings(&wire_trace, &secrets, "pre-checkpoint wire frames")?;
        assert_no_plaintext_substrings(&ckpt_1, &secrets, "relay checkpoint 1")?;

        drop(relay);
        let mut relay = Relay::restore(&ckpt_1).map_err(|e| format!("relay restore: {e}"))?;

        // Late-joining node C (id=30) connects after checkpoint restore and learns A via DBD sync.
        let mut node_c = spawn_bridged_node(&dir, 30, 3, &mut relay)?;
        node_c
            .state
            .configure_names_at(ring_a.config_for(30)?, now_wall_ms)
            .map_err(|e| format!("configure node_c: {e}"))?;
        nodes.push(node_c);
        pump_mesh(
            &mut relay,
            &mut nodes,
            &mut wire_trace,
            now_mono,
            now_wall_ms,
        )?;

        for label in ["worker-10", "gpu-alpha", "render-10"] {
            let resolved = nodes[2]
                .state
                .resolve_name_at(label, now_mono, now_wall_ms)
                .map_err(|e| format!("late-joiner node_c resolve '{label}': {e}"))?;
            if resolved != expected_a {
                return Err(format!("late-joiner mismatch for '{label}': {resolved:?}"));
            }
        }

        // C publishes its own primary + two aliases through the restored relay.
        nodes[2]
            .state
            .names
            .set("late-30", &["batch".to_owned(), "spool".to_owned()])
            .map_err(|e| format!("set node_c names: {e}"))?;
        nodes[2].state.mark_my_lsa_dirty();
        pump_mesh(
            &mut relay,
            &mut nodes,
            &mut wire_trace,
            now_mono,
            now_wall_ms,
        )?;

        let expected_c = ResolvedMachine {
            node_id: 30,
            incarnation: nodes[2].state.my_incarnation,
            primary: "late-30".to_owned(),
            aliases: vec!["batch".to_owned(), "spool".to_owned()],
        };
        for label in ["late-30", "batch", "spool"] {
            let res_a = nodes[0]
                .state
                .resolve_name_at(label, now_mono, now_wall_ms)
                .map_err(|e| format!("node_a resolve '{label}': {e}"))?;
            let res_b = nodes[1]
                .state
                .resolve_name_at(label, now_mono, now_wall_ms)
                .map_err(|e| format!("node_b resolve '{label}': {e}"))?;
            if res_a != expected_c || res_b != expected_c {
                return Err(format!("post-restore propagation mismatch for '{label}'"));
            }
        }

        // Isolated second mesh (distinct directory_key, scope, epoch, pins) shares the same Relay
        // and reuses exact same primary + two aliases without cross-mesh leakage.
        let mut node_d = spawn_bridged_node(&dir, 40, 4, &mut relay)?;
        node_d
            .state
            .configure_names_at(ring_b.config_for(40)?, now_wall_ms)
            .map_err(|e| format!("configure node_d: {e}"))?;
        node_d
            .state
            .names
            .set("late-30", &["batch".to_owned(), "spool".to_owned()])
            .map_err(|e| format!("set node_d names: {e}"))?;
        node_d.state.mark_my_lsa_dirty();

        let mut node_e = spawn_bridged_node(&dir, 50, 5, &mut relay)?;
        node_e
            .state
            .configure_names_at(ring_b.config_for(50)?, now_wall_ms)
            .map_err(|e| format!("configure node_e: {e}"))?;

        nodes.push(node_d);
        nodes.push(node_e);
        pump_mesh(
            &mut relay,
            &mut nodes,
            &mut wire_trace,
            now_mono,
            now_wall_ms,
        )?;

        let expected_d = ResolvedMachine {
            node_id: 40,
            incarnation: nodes[3].state.my_incarnation,
            primary: "late-30".to_owned(),
            aliases: vec!["batch".to_owned(), "spool".to_owned()],
        };
        for label in ["late-30", "batch", "spool"] {
            let mesh1_res = nodes[1]
                .state
                .resolve_name_at(label, now_mono, now_wall_ms)
                .map_err(|e| format!("mesh1 node_b resolve '{label}': {e}"))?;
            let mesh2_res = nodes[4]
                .state
                .resolve_name_at(label, now_mono, now_wall_ms)
                .map_err(|e| format!("mesh2 node_e resolve '{label}': {e}"))?;
            if mesh1_res != expected_c || mesh2_res != expected_d {
                return Err(format!("isolated mesh leakage for '{label}'"));
            }
        }
        if nodes[4]
            .state
            .resolve_name_at("worker-10", now_mono, now_wall_ms)
            != Err(ResolveError::Missing)
        {
            return Err("mesh2 unexpectedly resolved mesh1 label".to_owned());
        }

        // Dropping node A's link on Relay makes origin 10 unreachable -> Missing on B & C.
        relay
            .close(nodes[0].relay_conn)
            .map_err(|e| format!("relay.close(node_a): {e:?}"))?;
        nodes[0].connected = false;
        let cid_a = nodes[0].cid;
        nodes[0].state.drop_conn(cid_a);
        pump_mesh(
            &mut relay,
            &mut nodes,
            &mut wire_trace,
            now_mono,
            now_wall_ms,
        )?;

        for label in ["worker-10", "gpu-alpha", "render-10"] {
            if nodes[1].state.resolve_name_at(label, now_mono, now_wall_ms)
                != Err(ResolveError::Missing)
            {
                return Err(format!(
                    "node_b still resolved dropped origin for '{label}'"
                ));
            }
            if nodes[2].state.resolve_name_at(label, now_mono, now_wall_ms)
                != Err(ResolveError::Missing)
            {
                return Err(format!(
                    "node_c still resolved dropped origin for '{label}'"
                ));
            }
        }

        let ckpt_2 = relay
            .checkpoint()
            .map_err(|e| format!("relay checkpoint 2: {e}"))?;
        assert_no_plaintext_substrings(&wire_trace, &secrets, "full wire frames")?;
        assert_no_plaintext_substrings(&ckpt_2, &secrets, "relay checkpoint 2")?;

        for node in &mut nodes {
            node.state.cleanup_listener();
        }

        if system_load_count() != loads_before {
            return Err("mDNS system provider was loaded during private mesh naming".to_owned());
        }
        if active_handle_count() != handles_before {
            return Err("mDNS handle count changed during private mesh naming".to_owned());
        }
        Ok(())
    }

    fn cmd_configure(node: &NodeHandle, config: NameTrustConfig) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        if !node.send_cmd(NodeCmd::ConfigureNames { config, tx }) {
            return Err("ConfigureNames send_cmd failed".to_owned());
        }
        rx.recv()
            .map_err(|e| format!("ConfigureNames recv: {e}"))?
            .map_err(|e| format!("ConfigureNames: {e}"))
    }

    fn cmd_set_names(node: &NodeHandle, primary: &str, aliases: &[&str]) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        if !node.send_cmd(NodeCmd::SetNames {
            primary: primary.to_owned(),
            aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
            tx,
        }) {
            return Err("SetNames send_cmd failed".to_owned());
        }
        rx.recv()
            .map_err(|e| format!("SetNames recv: {e}"))?
            .map_err(|e| format!("SetNames: {e}"))?;
        Ok(())
    }

    fn cmd_resolve(node: &NodeHandle, name: &str) -> Result<ResolvedMachine, ResolveError> {
        let (tx, rx) = mpsc::channel();
        if !node.send_cmd(NodeCmd::ResolveName {
            name: name.to_owned(),
            tx,
        }) {
            return Err(ResolveError::Denied);
        }
        rx.recv().unwrap_or(Err(ResolveError::Denied))
    }

    fn add_link_endpoint(node: &NodeHandle, peer_id: u16, endpoint: &str) -> Result<(), String> {
        let target =
            resolve_endpoint(endpoint).map_err(|e| format!("resolve_endpoint({endpoint}): {e}"))?;
        let (tx, rx) = mpsc::channel();
        if !node.send_cmd(NodeCmd::AddLink {
            peer_id,
            target,
            tls: None,
            headers: Vec::new(),
            tx,
        }) {
            return Err("AddLink send_cmd failed".to_owned());
        }
        rx.recv()
            .map_err(|e| format!("AddLink recv: {e}"))?
            .map_err(|e| format!("AddLink: {e}"))?;
        Ok(())
    }

    #[test]
    fn live_tcp_loopback_private_names_never_invoke_mdns_or_dns() -> Result<(), String> {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::mesh::reset_handles();
        let loads_before = system_load_count();
        let handles_before = active_handle_count();

        let keyring = TestKeyring::new("tcp-loopback-names", 1, &[1, 2])?;
        let tcp_ep = ResolvedEndpoint::Tcp {
            host: "127.0.0.1".to_owned(),
            addrs: vec!["127.0.0.1:0".parse().map_err(|e| format!("parse: {e}"))?],
            tls: false,
        };
        let n1 = spawn_node_instance(1, tcp_ep.clone(), Vec::new(), None, None)
            .map_err(|e| format!("spawn n1: {e}"))?;
        let n2 = spawn_node_instance(2, tcp_ep, vec!["@mesh/n2:ready".to_owned()], None, None)
            .map_err(|e| format!("spawn n2: {e}"))?;

        cmd_configure(&n1, keyring.config_for(1)?)?;
        cmd_configure(&n2, keyring.config_for(2)?)?;
        cmd_set_names(&n2, "loopback-two", &["cache", "index"])?;
        add_link_endpoint(&n1, 2, n2.bound_addr())?;
        add_link_endpoint(&n2, 1, n1.bound_addr())?;

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut found = None;
        while Instant::now() < deadline {
            let routes = query_routes(&n1);
            if find_route_entry(&routes, "@mesh/n2:ready").is_some()
                && let Ok(machine) = cmd_resolve(&n1, "cache")
            {
                found = Some(machine);
                break;
            }
            std::thread::yield_now();
        }
        let machine = found.ok_or_else(|| "timed out resolving loopback-two".to_owned())?;
        if machine.node_id != 2
            || machine.primary != "loopback-two"
            || machine.aliases != vec!["cache".to_owned(), "index".to_owned()]
        {
            return Err(format!("unexpected resolved identity: {machine:?}"));
        }
        if cmd_resolve(&n1, "INDEX.") != Ok(machine) {
            return Err("alias INDEX. mismatch".to_owned());
        }
        if cmd_resolve(&n1, "no-such-node") != Err(ResolveError::Missing) {
            return Err("expected Missing for unknown host".to_owned());
        }

        n1.stop();
        n2.stop();
        crate::mesh::reset_handles();

        if system_load_count() != loads_before {
            return Err("mDNS system provider loaded during TCP loopback lookup".to_owned());
        }
        if active_handle_count() != handles_before {
            return Err("mDNS handles opened during TCP loopback lookup".to_owned());
        }
        Ok(())
    }
}
