use crate::FLAG_END_STREAM;

use super::*;
use crate::protocol::{Value, encode_value_vec};
use crate::routing::encode_lsa;

fn id(slot: u64) -> ConnectionId {
    ConnectionId {
        slot,
        generation: 1,
    }
}
fn bytes(frame: &RawFrame) -> Vec<u8> {
    let mut out = Vec::new();
    encode_raw_frame(frame, &mut out).unwrap();
    out
}
fn deliver(relay: &mut Relay, id: ConnectionId, frame: &RawFrame) {
    relay.input(id, &bytes(frame)).unwrap();
}
fn hello(peer: u16) -> RawFrame {
    Relay::frame(
        FrameKind::Hello,
        encode_value_vec(&Value::Map(vec![
            ("kind".into(), Value::Str("mesh".into())),
            ("node_id".into(), Value::Int(i64::from(peer))),
            ("lsa_endpoints".into(), Value::Int(1)),
        ])),
    )
}
fn frames(actions: Vec<Action>) -> Vec<(ConnectionId, RawFrame)> {
    actions
        .into_iter()
        .filter_map(|a| match a {
            Action::Send { connection, bytes } => {
                let mut d = FrameDecoder::default();
                d.push(&bytes);
                Some((connection, d.next_frame().unwrap().unwrap()))
            }
            Action::Close { .. } => None,
        })
        .collect()
}

#[test]
fn fragmented_handshake_and_stale_generation() {
    let mut r = Relay::new(1, 7);
    r.connect(id(1), None).unwrap();
    let data = bytes(&hello(2));
    r.input(id(1), &data[..5]).unwrap();
    assert_eq!(r.take_actions(), []);
    r.input(id(1), &data[5..]).unwrap();
    assert!(
        frames(r.take_actions())
            .iter()
            .any(|(_, f)| f.kind == FrameKind::Hello)
    );
    r.close(id(1)).unwrap();
    assert_eq!(r.connect(id(1), None), Err(RelayError::StaleGeneration));
    assert_eq!(r.input(id(1), &[]), Err(RelayError::UnknownConnection));
}
#[test]
fn routes_splices_and_disconnect() {
    let mut r = Relay::new(1, 7);
    for slot in 1..=2 {
        r.connect(id(slot), None).unwrap();
        deliver(&mut r, id(slot), &hello(u16::try_from(slot + 1).unwrap()));
    }
    r.take_actions();
    deliver(
        &mut r,
        id(2),
        &Relay::frame(
            FrameKind::Lsa,
            encode_lsa(3, 1, 1, &[1], &["service".into()]),
        ),
    );
    r.take_actions();
    let mut open = Relay::frame(FrameKind::Open, vec![42]);
    open.route = "service".into();
    open.ttl = 3;
    open.conv_id = 9;
    deliver(&mut r, id(1), &open);
    let forwarded = frames(r.take_actions());
    assert_eq!(forwarded.len(), 1);
    assert_eq!(forwarded[0].0, id(2));
    assert_eq!(forwarded[0].1.ttl, 2);
    let out_conv = forwarded[0].1.conv_id;
    let mut done = Relay::frame(FrameKind::Done, vec![]);
    done.conv_id = 9;
    deliver(&mut r, id(1), &done);
    r.take_actions();
    assert_eq!(r.splices.len(), 2);
    let mut item = Relay::frame(FrameKind::Item, vec![5]);
    item.flags = FLAG_END_STREAM;
    item.conv_id = out_conv;
    deliver(&mut r, id(2), &item);
    let result = frames(r.take_actions());
    assert_eq!(result[0].1.conv_id, 9);
    assert!(r.splices.is_empty());
    let mut open = Relay::frame(FrameKind::Open, vec![]);
    open.route = "service".into();
    open.ttl = 2;
    open.conv_id = 11;
    deliver(&mut r, id(1), &open);
    r.take_actions();
    r.close(id(2)).unwrap();
    let result = frames(r.take_actions());
    assert!(
        result
            .iter()
            .any(|(cid, f)| *cid == id(1) && f.kind == FrameKind::Error && f.conv_id == 11)
    );
    assert!(r.splices.is_empty());
}

fn transit_relay() -> Relay {
    let mut r = Relay::new(1, 7);
    for slot in 1..=2 {
        r.connect(id(slot), None).unwrap();
        deliver(&mut r, id(slot), &hello(u16::try_from(slot + 1).unwrap()));
    }
    deliver(
        &mut r,
        id(2),
        &Relay::frame(
            FrameKind::Lsa,
            encode_lsa(3, 1, 1, &[1], &["service".into()]),
        ),
    );
    r.take_actions();
    r
}
fn open(conv: u32) -> RawFrame {
    let mut f = Relay::frame(FrameKind::Open, vec![]);
    f.route = "service".into();
    f.ttl = 3;
    f.conv_id = conv;
    f
}

#[test]
fn allocation_wrap_and_duplicate_open_preserve_existing_splices() {
    let mut r = transit_relay();
    r.conns.get_mut(&id(2)).unwrap().next_conv = u32::MAX;
    deliver(&mut r, id(1), &open(9));
    assert_eq!(frames(r.take_actions())[0].1.conv_id, u32::MAX);
    deliver(&mut r, id(1), &open(11));
    assert_eq!(frames(r.take_actions())[0].1.conv_id, 1);
    r.conns.get_mut(&id(2)).unwrap().next_conv = u32::MAX;
    deliver(&mut r, id(1), &open(13));
    assert_eq!(frames(r.take_actions())[0].1.conv_id, 3);
    assert_eq!(r.active_splices(), 3);
    deliver(&mut r, id(1), &open(9));
    let actions = r.take_actions();
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, Action::Close { connection } if *connection == id(1)))
    );
    let cancels = frames(actions);
    assert_eq!(
        cancels
            .iter()
            .filter(|(_, f)| f.kind == FrameKind::Cancel)
            .count(),
        3
    );
    assert_eq!(r.active_splices(), 0);
}

#[test]
fn host_close_discards_abandoned_sends_but_keeps_open_before_cancel() {
    let mut r = transit_relay();
    deliver(&mut r, id(1), &open(9));
    let ping = Relay::frame(FrameKind::Ping, vec![]);
    deliver(&mut r, id(1), &ping);
    r.close(id(1)).unwrap();
    let actions = r.take_actions();
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, Action::Send { connection, .. } if *connection == id(1)))
    );
    let sent = frames(actions);
    let kinds: Vec<_> = sent
        .iter()
        .filter(|(cid, _)| *cid == id(2))
        .map(|(_, f)| f.kind)
        .collect();
    assert_eq!(&kinds[..2], &[FrameKind::Open, FrameKind::Cancel]);
    assert_eq!(r.active_splices(), 0);
}

#[test]
fn endpoint_aware_and_legacy_dbd_exchange() {
    use crate::routing::{decode_lsa, encode_dbd_summary, encode_endpoint_dbd};
    let mut r = Relay::new(1, 7);
    r.set_endpoints(vec!["tcp://example.com:443".into()])
        .unwrap();
    for (slot, aware) in [(1, false), (2, true)] {
        r.connect(id(slot), None).unwrap();
        let mut h = hello(u16::try_from(slot + 1).unwrap());
        if !aware {
            h.payload = encode_value_vec(&Value::Map(vec![
                ("kind".into(), Value::Str("mesh".into())),
                (
                    "node_id".into(),
                    Value::Int(i64::try_from(slot + 1).unwrap()),
                ),
            ]));
        }
        deliver(&mut r, id(slot), &h);
        r.take_actions();
        let payload = if aware {
            encode_endpoint_dbd(&[])
        } else {
            encode_dbd_summary(&[])
        };
        deliver(&mut r, id(slot), &Relay::frame(FrameKind::Dbd, payload));
        let entries = frames(r.take_actions());
        let own = entries
            .iter()
            .find_map(|(_, f)| {
                (f.kind == FrameKind::Lsa)
                    .then(|| decode_lsa(&f.payload))
                    .flatten()
                    .filter(|l| l.origin == 1)
            })
            .unwrap();
        assert_eq!(!own.endpoints.is_empty(), aware);
    }
}

#[test]
fn route_cache_refreshes_when_lsa_changes() {
    let mut r = transit_relay();
    deliver(&mut r, id(1), &open(9));
    assert_eq!(r.active_splices(), 1);
    assert!(r.route_cache.borrow().is_some());
    r.take_actions();
    deliver(
        &mut r,
        id(2),
        &Relay::frame(FrameKind::Lsa, encode_lsa(3, 1, 2, &[1], &[])),
    );
    assert!(r.route_cache.borrow().is_none());
    r.take_actions();
    deliver(&mut r, id(1), &open(11));
    assert!(
        frames(r.take_actions())
            .iter()
            .any(|(cid, frame)| *cid == id(1)
                && frame.kind == FrameKind::Error
                && frame.conv_id == 11)
    );
    assert_eq!(r.active_splices(), 1);
}

fn hello_caps(peer: u16, endpoints: bool, names: bool) -> RawFrame {
    let mut entries = vec![
        ("kind".into(), Value::Str("mesh".into())),
        ("node_id".into(), Value::Int(i64::from(peer))),
    ];
    if endpoints {
        entries.push(("lsa_endpoints".into(), Value::Int(1)));
    }
    if names {
        entries.push(("lsa_names".into(), Value::Int(1)));
    }
    Relay::frame(FrameKind::Hello, encode_value_vec(&Value::Map(entries)))
}

#[test]
fn mixed_peers_project_exact_wire_bytes_and_preserve_opaque_names_record() {
    use crate::routing::{
        ExtendedDbdEntry, ExtendedLsaData, LsaData, decode_dbd_summary, decode_endpoint_dbd,
        decode_extended_dbd, decode_extended_lsa, encode_dbd_summary, encode_endpoint_dbd,
        encode_extended_dbd, encode_extended_lsa,
    };

    let mut r = Relay::new(1, 7);
    r.set_endpoints(vec!["tcp://relay.example:443".into()])
        .unwrap();

    // Slot 1: legacy, Slot 2: endpoint-only, Slot 3: name-aware, Slot 4: name-aware source
    let caps = [
        (1u64, 2u16, false, false),
        (2, 3, true, false),
        (3, 4, true, true),
        (4, 5, true, true),
    ];
    for (slot, peer, ep, nm) in caps {
        r.connect(id(slot), None).unwrap();
        deliver(&mut r, id(slot), &hello_caps(peer, ep, nm));
    }
    let handshake_actions = frames(r.take_actions());
    // Relay advertises both lsa_endpoints=1 and lsa_names=1 in its own Hello.
    let sent_hello = handshake_actions
        .iter()
        .find_map(|(cid, f)| (*cid == id(3) && f.kind == FrameKind::Hello).then_some(&f.payload))
        .unwrap();
    let hello_val = crate::protocol::decode_value(sent_hello).unwrap();
    assert_eq!(hello_val.get_i64("lsa_endpoints"), Some(1));
    assert_eq!(hello_val.get_i64("lsa_names"), Some(1));

    // Peer 5 sends an extended LSA for origin 50 with arbitrary non-UTF8 opaque bytes.
    let opaque_record: Vec<u8> = vec![0x00, 0xff, 0x42, 0x80, 0x99, b'N', b'M', 0x01, 0xfe];
    let ext_lsa = ExtendedLsaData {
        base: LsaData {
            origin: 50,
            incarnation: 3,
            seq: 9,
            neighbors: vec![5],
            routes: vec!["svc.alpha".into()],
            endpoints: vec!["wss://node50.example:8443/mesh".into()],
        },
        names_record: Some(opaque_record.clone()),
    };
    let wire_in = encode_extended_lsa(&ext_lsa).unwrap();
    deliver(&mut r, id(4), &Relay::frame(FrameKind::Lsa, wire_in));

    let flooded = frames(r.take_actions());
    let lsa_for = |slot: u64| -> Vec<u8> {
        flooded
            .iter()
            .find(|(cid, f)| *cid == id(slot) && f.kind == FrameKind::Lsa)
            .map(|(_, f)| f.payload.clone())
            .unwrap()
    };

    // Legacy peer gets base only (no EP, no NM).
    let legacy_decoded = decode_extended_lsa(&lsa_for(1)).unwrap();
    assert_eq!(legacy_decoded.base.endpoints, Vec::<String>::new());
    assert_eq!(legacy_decoded.names_record, None);

    // Endpoint-only peer gets EP only (no NM).
    let ep_decoded = decode_extended_lsa(&lsa_for(2)).unwrap();
    assert_eq!(
        ep_decoded.base.endpoints,
        vec!["wss://node50.example:8443/mesh".to_string()]
    );
    assert_eq!(ep_decoded.names_record, None);

    // Name-aware peer gets EP + exact byte-for-byte opaque NM record.
    let nm_decoded = decode_extended_lsa(&lsa_for(3)).unwrap();
    assert_eq!(nm_decoded, ext_lsa);
    assert_eq!(
        nm_decoded.names_record.as_deref(),
        Some(opaque_record.as_slice())
    );

    // Verify DBD projection on late-joining peers of each capability class.
    for (slot, peer, ep, nm) in [
        (5u64, 6u16, false, false),
        (6, 7, true, false),
        (7, 8, true, true),
    ] {
        r.connect(id(slot), None).unwrap();
        deliver(&mut r, id(slot), &hello_caps(peer, ep, nm));
        let sent = frames(r.take_actions());
        let dbd_payload = sent
            .iter()
            .find(|(cid, f)| *cid == id(slot) && f.kind == FrameKind::Dbd)
            .map(|(_, f)| &f.payload)
            .unwrap();
        if !ep {
            let decoded = decode_dbd_summary(dbd_payload).unwrap();
            assert!(decoded.iter().any(|&(o, i, s)| o == 50 && i == 3 && s == 9));
        } else if !nm {
            let decoded = decode_endpoint_dbd(dbd_payload).unwrap();
            assert!(
                decoded
                    .iter()
                    .any(|&(o, i, s, has_ep)| o == 50 && i == 3 && s == 9 && has_ep)
            );
        } else {
            let decoded = decode_extended_dbd(dbd_payload).unwrap();
            assert!(decoded.contains(&ExtendedDbdEntry {
                origin: 50,
                incarnation: 3,
                seq: 9,
                has_endpoints: true,
                has_names: true,
            }));
        }
    }

    // Empty DBD from each late joiner sends only its projected LSA.
    deliver(
        &mut r,
        id(5),
        &Relay::frame(FrameKind::Dbd, encode_dbd_summary(&[])),
    );
    let p5 = frames(r.take_actions());
    assert!(p5.iter().all(|(_, f)| {
        let d = decode_extended_lsa(&f.payload).unwrap();
        d.base.endpoints.is_empty() && d.names_record.is_none()
    }));

    deliver(
        &mut r,
        id(6),
        &Relay::frame(FrameKind::Dbd, encode_endpoint_dbd(&[])),
    );
    let p6 = frames(r.take_actions());
    assert!(p6.iter().all(|(_, f)| {
        decode_extended_lsa(&f.payload)
            .unwrap()
            .names_record
            .is_none()
    }));

    deliver(
        &mut r,
        id(7),
        &Relay::frame(FrameKind::Dbd, encode_extended_dbd(&[])),
    );
    let p7 = frames(r.take_actions());
    let p7_origin50 = p7
        .iter()
        .find_map(|(_, f)| decode_extended_lsa(&f.payload).filter(|l| l.base.origin == 50))
        .unwrap();
    assert_eq!(
        p7_origin50.names_record.as_deref(),
        Some(opaque_record.as_slice())
    );
}

#[test]
fn equal_version_enrichment_both_orders_and_dbd_resync() {
    use crate::routing::{
        ExtendedDbdEntry, ExtendedLsaData, LsaData, decode_extended_lsa, encode_extended_dbd,
        encode_extended_lsa,
    };

    let mut r = Relay::new(1, 7);
    for (slot, peer) in [(1u64, 2u16), (2, 3), (3, 4)] {
        r.connect(id(slot), None).unwrap();
        deliver(&mut r, id(slot), &hello_caps(peer, true, true));
    }
    r.take_actions();

    let rec_a = vec![1, 2, 3, 4];
    let rec_b = vec![9, 8, 7, 6];

    // Order A: EP-only arrives first for origin 20 at (1, 5), then NM-enriched arrives at (1, 5).
    let ep_only = ExtendedLsaData {
        base: LsaData {
            origin: 20,
            incarnation: 1,
            seq: 5,
            neighbors: vec![2],
            routes: vec!["r".into()],
            endpoints: vec!["tcp://a.example:443".into()],
        },
        names_record: None,
    };
    deliver(
        &mut r,
        id(1),
        &Relay::frame(FrameKind::Lsa, encode_extended_lsa(&ep_only).unwrap()),
    );
    r.take_actions();

    let nm_enriched = ExtendedLsaData {
        names_record: Some(rec_a.clone()),
        ..ep_only.clone()
    };
    deliver(
        &mut r,
        id(2),
        &Relay::frame(FrameKind::Lsa, encode_extended_lsa(&nm_enriched).unwrap()),
    );
    let flooded = frames(r.take_actions());
    assert_eq!(flooded.len(), 2); // flooded to slot 1 and slot 3
    for (_, frame) in &flooded {
        let decoded = decode_extended_lsa(&frame.payload).unwrap();
        assert_eq!(decoded, nm_enriched);
    }

    // Conflicting equal-version names_record is rejected and not flooded.
    let conflict = ExtendedLsaData {
        names_record: Some(rec_b.clone()),
        ..ep_only.clone()
    };
    deliver(
        &mut r,
        id(2),
        &Relay::frame(FrameKind::Lsa, encode_extended_lsa(&conflict).unwrap()),
    );
    assert_eq!(r.take_actions(), []);

    // Order B: NM-only arrives first for origin 30 at (2, 1), then EP arrives at (2, 1).
    let nm_only = ExtendedLsaData {
        base: LsaData {
            origin: 30,
            incarnation: 2,
            seq: 1,
            neighbors: vec![3],
            routes: vec![],
            endpoints: vec![],
        },
        names_record: Some(rec_b.clone()),
    };
    deliver(
        &mut r,
        id(2),
        &Relay::frame(FrameKind::Lsa, encode_extended_lsa(&nm_only).unwrap()),
    );
    r.take_actions();

    let ep_late = ExtendedLsaData {
        base: LsaData {
            endpoints: vec!["tcp://b.example:443".into()],
            ..nm_only.base.clone()
        },
        names_record: None,
    };
    deliver(
        &mut r,
        id(1),
        &Relay::frame(FrameKind::Lsa, encode_extended_lsa(&ep_late).unwrap()),
    );
    let merged_flood = frames(r.take_actions());
    assert_eq!(merged_flood.len(), 2);
    for (_, frame) in &merged_flood {
        let decoded = decode_extended_lsa(&frame.payload).unwrap();
        assert_eq!(
            decoded.base.endpoints,
            vec!["tcp://b.example:443".to_string()]
        );
        assert_eq!(decoded.names_record.as_deref(), Some(rec_b.as_slice()));
    }

    // DBD resynchronization: peer 3 reports origin 20 at (1, 5) with has_names=false,
    // and origin 30 at (2, 1) with has_endpoints=true, has_names=true.
    let dbd = encode_extended_dbd(&[
        ExtendedDbdEntry {
            origin: 1,
            incarnation: 7,
            seq: 4,
            has_endpoints: false,
            has_names: false,
        },
        ExtendedDbdEntry {
            origin: 20,
            incarnation: 1,
            seq: 5,
            has_endpoints: true,
            has_names: false,
        },
        ExtendedDbdEntry {
            origin: 30,
            incarnation: 2,
            seq: 1,
            has_endpoints: true,
            has_names: true,
        },
    ]);
    deliver(&mut r, id(3), &Relay::frame(FrameKind::Dbd, dbd));
    let resync = frames(r.take_actions());
    assert_eq!(resync.len(), 1);
    let resync_lsa = decode_extended_lsa(&resync[0].1.payload).unwrap();
    assert_eq!(resync_lsa.base.origin, 20);
    assert_eq!(resync_lsa.names_record.as_deref(), Some(rec_a.as_slice()));

    // Newer version without names_record never inherits stale bytes from old version.
    let newer_without_names = ExtendedLsaData {
        base: LsaData {
            origin: 20,
            incarnation: 1,
            seq: 6,
            neighbors: vec![2],
            routes: vec!["r".into()],
            endpoints: vec!["tcp://a.example:443".into()],
        },
        names_record: None,
    };
    deliver(
        &mut r,
        id(1),
        &Relay::frame(
            FrameKind::Lsa,
            encode_extended_lsa(&newer_without_names).unwrap(),
        ),
    );
    let newer_flood = frames(r.take_actions());
    assert_eq!(newer_flood.len(), 2);
    assert_eq!(
        decode_extended_lsa(&newer_flood[0].1.payload)
            .unwrap()
            .names_record,
        None
    );
}

#[test]
fn rejects_unsolicited_names_and_never_adopts_remote_record_as_own() {
    use crate::routing::{
        ExtendedDbdEntry, ExtendedLsaData, LsaData, decode_extended_lsa, encode_extended_dbd,
        encode_extended_lsa,
    };

    let mut r = Relay::new(1, 7);
    // Slot 1: legacy; Slot 2: endpoint-only; Slot 3: names=1 WITHOUT endpoints=1; Slot 4: full.
    for (slot, peer, ep, nm) in [
        (1u64, 2u16, false, false),
        (2, 3, true, false),
        (3, 4, false, true),
        (4, 5, true, true),
    ] {
        r.connect(id(slot), None).unwrap();
        deliver(&mut r, id(slot), &hello_caps(peer, ep, nm));
    }
    r.take_actions();

    // Verify peer 4 (lsa_names=1 without lsa_endpoints=1) has both endpoints=false and names=false.
    assert!(!r.conns.get(&id(3)).unwrap().endpoints);
    assert!(!r.conns.get(&id(3)).unwrap().names);

    let lsa_with_nm = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 88,
            incarnation: 1,
            seq: 1,
            neighbors: vec![2],
            routes: vec![],
            endpoints: vec!["tcp://e.example:443".into()],
        },
        names_record: Some(vec![0xaa, 0xbb]),
    })
    .unwrap();
    let lsa_nm_only = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 89,
            incarnation: 1,
            seq: 1,
            neighbors: vec![2],
            routes: vec![],
            endpoints: vec![],
        },
        names_record: Some(vec![0xcc, 0xdd]),
    })
    .unwrap();

    // Legacy, endpoint-only, and names-without-endpoints peers cannot inject NM LSAs.
    for slot in [1u64, 2, 3] {
        deliver(
            &mut r,
            id(slot),
            &Relay::frame(FrameKind::Lsa, lsa_with_nm.clone()),
        );
        deliver(
            &mut r,
            id(slot),
            &Relay::frame(FrameKind::Lsa, lsa_nm_only.clone()),
        );
        assert_eq!(r.take_actions(), []);
    }
    assert!(!r.lsdb.contains_key(&88));
    assert!(!r.lsdb.contains_key(&89));

    // Unsolicited NM bitmap in DBD from legacy, endpoint-only, or names-without-endpoints is ignored.
    let bad_dbd = encode_extended_dbd(&[ExtendedDbdEntry {
        origin: 99,
        incarnation: 1,
        seq: 1,
        has_endpoints: false,
        has_names: true,
    }]);
    for slot in [1u64, 2, 3] {
        deliver(
            &mut r,
            id(slot),
            &Relay::frame(FrameKind::Dbd, bad_dbd.clone()),
        );
        assert_eq!(r.take_actions(), []);
    }

    // Spoofed LSA with origin == self.node_id carrying names_record bumps incarnation and originates names_record: None.
    let spoofed_own = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 1,
            incarnation: 99,
            seq: 1,
            neighbors: vec![2],
            routes: vec![],
            endpoints: vec![],
        },
        names_record: Some(vec![1, 2, 3]),
    })
    .unwrap();
    deliver(&mut r, id(4), &Relay::frame(FrameKind::Lsa, spoofed_own));
    let own = r.lsdb.get(&1).unwrap();
    assert_eq!(own.base.incarnation, 100);
    assert_eq!(own.names_record, None);
    let flooded = frames(r.take_actions());
    assert!(
        flooded
            .iter()
            .filter(|(_, f)| f.kind == FrameKind::Lsa)
            .all(|(_, f)| decode_extended_lsa(&f.payload)
                .unwrap()
                .names_record
                .is_none())
    );
}
