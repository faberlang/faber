use super::{lsa_payload_for_peer, should_accept_lsa};
use crate::mesh::types::LsaEntry;
use faber_channel_wire::routing::{decode_lsa, encode_lsa, encode_lsa_with_endpoints};

#[test]
fn legacy_first_is_enriched_and_never_downgraded() {
    let routes = vec!["service".to_owned()];
    let endpoints = vec!["tcp://example.com:9000".to_owned()];
    let legacy = encode_lsa(7, 1, 2, &[3], &routes);
    let rich = encode_lsa_with_endpoints(7, 1, 2, &[3], &routes, &endpoints).unwrap();
    let mut entry = LsaEntry {
        origin: 7,
        incarnation: 1,
        seq: 2,
        neighbors: vec![3],
        routes,
        endpoints: Vec::new(),
        raw_payload: legacy.clone(),
    };
    let decoded = decode_lsa(&rich).unwrap();
    assert!(should_accept_lsa(&entry, &decoded));
    entry.endpoints = endpoints;
    entry.raw_payload = rich.clone();
    assert!(!should_accept_lsa(&entry, &decode_lsa(&legacy).unwrap()));
    assert_eq!(lsa_payload_for_peer(&entry, false), legacy);
    assert_eq!(lsa_payload_for_peer(&entry, true), rich);
}

#[cfg(unix)]
#[test]
fn raw_peers_negotiate_legacy_and_endpoint_dbd() {
    use crate::TEST_LOCK;
    use crate::channel::transport::ResolvedEndpoint;
    use crate::mesh::node::spawn_node_instance;
    use crate::mesh::types::NodeCmd;
    use faber_channel_wire::protocol::{
        FrameDecoder, FrameKind, RawFrame, Value, encode_raw_frame,
    };
    use faber_channel_wire::routing::{encode_dbd_summary, encode_endpoint_dbd};
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;
    use std::time::Duration;

    fn send(stream: &mut UnixStream, frame: &RawFrame) {
        let mut bytes = Vec::new();
        encode_raw_frame(frame, &mut bytes).unwrap();
        stream.write_all(&bytes).unwrap();
    }
    fn frame(kind: FrameKind, payload: Vec<u8>, seq: u32) -> RawFrame {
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
    fn barrier(stream: &mut UnixStream, decoder: &mut FrameDecoder, seq: u32) -> Vec<RawFrame> {
        send(stream, &frame(FrameKind::Ping, Vec::new(), seq));
        let mut result = Vec::new();
        let mut bytes = [0; 8192];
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
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::Builder::new()
        .prefix("mesh-compat-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("node.sock").to_string_lossy().into_owned();
    let node = spawn_node_instance(
        1,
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
    for upgraded in [false, true] {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::AddLink {
            peer_id: 0,
            target: ResolvedEndpoint::Unix(
                dir.path().join("peer.sock").to_string_lossy().into_owned()
            ),
            tls: None,
            headers: Vec::new(),
            tx
        }));
        assert!(rx.recv().unwrap().unwrap());
        let mut stream = UnixStream::connect(&sock).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut decoder = FrameDecoder::default();
        let mut hello = vec![
            ("kind".to_owned(), Value::Str("mesh".to_owned())),
            ("node_id".to_owned(), Value::Int(0)),
        ];
        if upgraded {
            hello.push(("lsa_endpoints".to_owned(), Value::Int(1)));
        }
        send(
            &mut stream,
            &RawFrame::with_value(FrameKind::Hello, 0, 1, 0, 0, "", &Value::Map(hello)),
        );
        let mut frames = barrier(&mut stream, &mut decoder, 1);
        // Force the coalesced local advertisement before asking for its version.
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::Endpoints { tx }));
        let _ = rx.recv().unwrap();
        frames.extend(barrier(&mut stream, &mut decoder, 2));
        let lsa = frames
            .iter()
            .filter(|f| f.kind == FrameKind::Lsa)
            .filter_map(|f| decode_lsa(&f.payload))
            .filter(|l| l.origin == 1)
            .max_by_key(|l| (l.incarnation, l.seq))
            .unwrap();
        assert_eq!(lsa.routes, vec!["service"]);
        assert_eq!(!lsa.endpoints.is_empty(), upgraded);
        let summary = if upgraded {
            encode_endpoint_dbd(&[(1, lsa.incarnation, lsa.seq, false)])
        } else {
            encode_dbd_summary(&[])
        };
        send(&mut stream, &frame(FrameKind::Dbd, summary, 0));
        let response = barrier(&mut stream, &mut decoder, 3);
        let replay = response
            .iter()
            .filter(|f| f.kind == FrameKind::Lsa)
            .filter_map(|f| decode_lsa(&f.payload))
            .find(|l| l.origin == 1)
            .unwrap();
        assert_eq!(replay.routes, vec!["service"]);
        assert_eq!(!replay.endpoints.is_empty(), upgraded);
        if upgraded {
            send(
                &mut stream,
                &frame(
                    FrameKind::Dbd,
                    encode_endpoint_dbd(&[(1, lsa.incarnation, lsa.seq, true)]),
                    0,
                ),
            );
            let response = barrier(&mut stream, &mut decoder, 4);
            assert!(!response.iter().any(|f| f.kind == FrameKind::Lsa));
        }
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::DropLink { peer_id: 0, tx }));
        assert!(rx.recv().unwrap());
    }
    node.stop();
}
