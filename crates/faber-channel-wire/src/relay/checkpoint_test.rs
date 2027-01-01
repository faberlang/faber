use super::*;
use crate::protocol::{FrameKind, RawFrame, Value, encode_raw_frame, encode_value_vec};
use crate::routing::encode_lsa;

fn id(slot: u64) -> ConnectionId {
    ConnectionId {
        slot,
        generation: 1,
    }
}
fn encoded(frame: &RawFrame) -> Vec<u8> {
    let mut bytes = Vec::new();
    encode_raw_frame(frame, &mut bytes).unwrap();
    bytes
}
fn deliver(relay: &mut Relay, id: ConnectionId, frame: &RawFrame) {
    relay.input(id, &encoded(frame)).unwrap();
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

#[test]
fn partial_handshake_and_generation_survive() {
    let mut relay = Relay::new(1, 4);
    relay.connect(id(3), None).unwrap();
    relay.close(id(3)).unwrap();
    relay.connect(id(1), None).unwrap();
    let hello = encoded(&hello(2));
    relay.input(id(1), &hello[..7]).unwrap();
    let saved = relay.checkpoint().unwrap();
    let mut restored = Relay::restore(&saved).unwrap();
    assert_eq!(saved, restored.checkpoint().unwrap());
    assert_eq!(
        restored.connect(id(3), None),
        Err(super::super::RelayError::StaleGeneration)
    );
    restored.input(id(1), &hello[7..]).unwrap();
    assert!(
        restored
            .take_actions()
            .iter()
            .any(|action| matches!(action, super::super::Action::Send { .. }))
    );
}

#[test]
fn undrained_actions_and_invalid_snapshots_fail_closed() {
    let mut relay = Relay::new(1, 1);
    relay.connect(id(1), Some(2)).unwrap();
    assert_eq!(relay.checkpoint(), Err(CheckpointError::PendingActions));
    relay.take_actions();
    let saved = relay.checkpoint().unwrap();
    for end in 0..saved.len() {
        assert!(Relay::restore(&saved[..end]).is_err());
    }
    let mut bad = saved.clone();
    bad[4] ^= 1;
    assert!(Relay::restore(&bad).is_err());
    let mut trailing = saved;
    trailing.push(0);
    assert!(Relay::restore(&trailing).is_err());
}

#[test]
fn partial_prefix_validation_matches_restore() {
    for fragment in [&b"X"[..], &b"FCH1\xff"[..]] {
        let mut relay = Relay::new(1, 1);
        relay.connect(id(1), None).unwrap();
        assert!(matches!(
            relay.input(id(1), fragment),
            Err(super::super::RelayError::Protocol(_))
        ));
        assert!(relay.take_actions().iter().any(|action| matches!(action, super::super::Action::Close { connection } if *connection == id(1))));
        let saved = relay.checkpoint().unwrap();
        assert!(Relay::restore(&saved).is_ok());
    }

    let mut frame = Relay::frame(FrameKind::Open, vec![1]);
    frame.route = "é".into();
    let encoded = encoded(&frame);
    let mut relay = Relay::new(1, 1);
    relay.connect(id(1), None).unwrap();
    let split = crate::protocol::HEADER_LEN + 1;
    relay.input(id(1), &encoded[..split]).unwrap();
    let saved = relay.checkpoint().unwrap();
    let mut restored = Relay::restore(&saved).unwrap();
    assert_eq!(saved, restored.checkpoint().unwrap());
    restored.input(id(1), &encoded[split..]).unwrap();

    let mut invalid = encoded[..split].to_vec();
    *invalid.last_mut().unwrap() = 0xff;
    let mut relay = Relay::new(1, 1);
    relay.connect(id(1), None).unwrap();
    assert!(matches!(
        relay.input(id(1), &invalid),
        Err(super::super::RelayError::Protocol(
            crate::protocol::ProtoError::InvalidUtf8
        ))
    ));
}

#[test]
fn splice_half_close_survives_and_disconnect_reports_failure() {
    let mut relay = Relay::new(1, 1);
    for slot in 1..=2 {
        relay.connect(id(slot), None).unwrap();
        deliver(
            &mut relay,
            id(slot),
            &hello(u16::try_from(slot + 1).unwrap()),
        );
    }
    relay.take_actions();
    deliver(
        &mut relay,
        id(2),
        &Relay::frame(
            FrameKind::Lsa,
            encode_lsa(3, 1, 1, &[1], &["service".into()]),
        ),
    );
    relay.take_actions();
    let mut open = Relay::frame(FrameKind::Open, vec![]);
    open.route = "service".into();
    open.ttl = 3;
    open.conv_id = 9;
    deliver(&mut relay, id(1), &open);
    relay.take_actions();
    let mut done = Relay::frame(FrameKind::Done, vec![]);
    done.conv_id = 9;
    deliver(&mut relay, id(1), &done);
    relay.take_actions();
    let snapshot = relay.checkpoint().unwrap();
    let mut inconsistent = snapshot.clone();
    *inconsistent.last_mut().unwrap() ^= 1;
    assert!(Relay::restore(&inconsistent).is_err());
    // Both copies of the locally allocated conversation must agree and have
    // the local allocator's parity; mutate both so reciprocity still holds.
    let mut bad_parity = snapshot.clone();
    let end = bad_parity.len();
    bad_parity[end - 46] ^= 1;
    bad_parity[end - 25] ^= 1;
    assert!(Relay::restore(&bad_parity).is_err());
    let mut zero_conv = snapshot.clone();
    zero_conv[end - 46..end - 42].fill(0);
    zero_conv[end - 25..end - 21].fill(0);
    assert!(Relay::restore(&zero_conv).is_err());
    let mut restored = Relay::restore(&snapshot).unwrap();
    assert_eq!(snapshot, restored.checkpoint().unwrap());
    assert_eq!(restored.splices.len(), 2);
    restored.close(id(2)).unwrap();
    assert!(restored.splices.is_empty());
    assert!(restored.take_actions().iter().any(
        |a| matches!(a, super::super::Action::Send { connection, .. } if *connection == id(1))
    ));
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

fn push_blob(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&u32::try_from(bytes.len()).unwrap().to_le_bytes());
    out.extend_from_slice(bytes);
}

#[test]
fn v1_checkpoint_fixture_restores_without_names_and_rejects_nm_trailer() {
    use crate::routing::{
        ExtendedLsaData, LsaData, encode_extended_lsa, encode_lsa_with_endpoints,
    };

    // Hand-build a V1 checkpoint (FREL\x01\0\0\0) for node 1 with one Mesh peer (node 2, endpoints=true)
    // and one remote LSA (origin 10) carrying an endpoint.
    let mut v1 = Vec::new();
    v1.extend_from_slice(MAGIC_V1);
    v1.extend_from_slice(&1u16.to_le_bytes()); // node_id
    v1.extend_from_slice(&5u64.to_le_bytes()); // incarnation
    v1.extend_from_slice(&2u64.to_le_bytes()); // seq
    v1.extend_from_slice(&1u32.to_le_bytes()); // 1 generation
    v1.extend_from_slice(&1u64.to_le_bytes()); // slot 1
    v1.extend_from_slice(&1u64.to_le_bytes()); // gen 1

    let own_lsa = encode_lsa_with_endpoints(1, 5, 2, &[2], &[], &[]).unwrap();
    let remote_lsa = encode_lsa_with_endpoints(
        10,
        3,
        4,
        &[2],
        &["svc".into()],
        &["tcp://peer10.example:443".into()],
    )
    .unwrap();
    v1.extend_from_slice(&2u32.to_le_bytes()); // 2 LSAs
    push_blob(&mut v1, &own_lsa);
    push_blob(&mut v1, &remote_lsa);

    v1.extend_from_slice(&1u32.to_le_bytes()); // 1 connection
    v1.extend_from_slice(&1u64.to_le_bytes()); // slot 1
    v1.extend_from_slice(&1u64.to_le_bytes()); // gen 1
    v1.push(2); // Role::Mesh
    v1.extend_from_slice(&2u16.to_le_bytes()); // peer 2
    v1.push(1); // endpoints = true
    v1.extend_from_slice(&1u32.to_le_bytes()); // next_conv = 1 (since node_id 1 < peer 2)
    push_blob(&mut v1, &[]); // pending_bytes
    v1.extend_from_slice(&0u32.to_le_bytes()); // 0 splices

    let mut restored = Relay::restore(&v1).unwrap();
    let conn = restored.conns.get(&id(1)).unwrap();
    assert!(conn.endpoints);
    assert!(!conn.names);
    assert_eq!(restored.lsdb.get(&10).unwrap().names_record, None);
    assert_eq!(
        restored.lsdb.get(&10).unwrap().base.endpoints,
        vec!["tcp://peer10.example:443".to_string()]
    );

    // Unsolicited NM LSA on the V1-restored connection is rejected because names == false.
    let nm_lsa = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 20,
            incarnation: 1,
            seq: 1,
            neighbors: vec![2],
            routes: vec![],
            endpoints: vec![],
        },
        names_record: Some(vec![1, 2, 3]),
    })
    .unwrap();
    deliver(
        &mut restored,
        id(1),
        &Relay::frame(FrameKind::Lsa, nm_lsa.clone()),
    );
    assert!(!restored.lsdb.contains_key(&20));
    assert_eq!(restored.take_actions(), []);

    // Saving a restored V1 relay produces a V2 checkpoint that round-trips cleanly.
    let v2 = restored.checkpoint().unwrap();
    assert_eq!(&v2[..8], MAGIC_V2);
    assert_eq!(v2, Relay::restore(&v2).unwrap().checkpoint().unwrap());

    // A V1 checkpoint containing an NM trailer in an LSA blob must fail closed.
    let mut bad_v1 = Vec::new();
    bad_v1.extend_from_slice(MAGIC_V1);
    bad_v1.extend_from_slice(&1u16.to_le_bytes());
    bad_v1.extend_from_slice(&5u64.to_le_bytes());
    bad_v1.extend_from_slice(&2u64.to_le_bytes());
    bad_v1.extend_from_slice(&1u32.to_le_bytes());
    bad_v1.extend_from_slice(&1u64.to_le_bytes());
    bad_v1.extend_from_slice(&1u64.to_le_bytes());
    bad_v1.extend_from_slice(&2u32.to_le_bytes());
    push_blob(&mut bad_v1, &own_lsa);
    push_blob(&mut bad_v1, &nm_lsa);
    bad_v1.extend_from_slice(&1u32.to_le_bytes());
    bad_v1.extend_from_slice(&1u64.to_le_bytes());
    bad_v1.extend_from_slice(&1u64.to_le_bytes());
    bad_v1.push(2);
    bad_v1.extend_from_slice(&2u16.to_le_bytes());
    bad_v1.push(1);
    bad_v1.extend_from_slice(&1u32.to_le_bytes());
    push_blob(&mut bad_v1, &[]);
    bad_v1.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        Relay::restore(&bad_v1),
        Err(CheckpointError::Invalid)
    ));
}

#[test]
fn partial_extended_lsa_frame_restores_and_forwards_once() {
    use crate::routing::{ExtendedLsaData, LsaData, decode_extended_lsa, encode_extended_lsa};

    let mut relay = Relay::new(1, 1);
    for (slot, peer) in [(1u64, 2u16), (2, 3)] {
        relay.connect(id(slot), None).unwrap();
        deliver(&mut relay, id(slot), &hello_caps(peer, true, true));
    }
    relay.take_actions();

    let opaque = vec![0xde, 0xad, 0xbe, 0xef, 0x00, 0x7f];
    let ext = ExtendedLsaData {
        base: LsaData {
            origin: 40,
            incarnation: 2,
            seq: 3,
            neighbors: vec![2],
            routes: vec!["svc".into()],
            endpoints: vec!["tls://node40.example:7443".into()],
        },
        names_record: Some(opaque.clone()),
    };
    let wire_frame = encoded(&Relay::frame(
        FrameKind::Lsa,
        encode_extended_lsa(&ext).unwrap(),
    ));
    let split = wire_frame.len() - 4;
    relay.input(id(1), &wire_frame[..split]).unwrap();
    assert_eq!(relay.take_actions(), []);

    let saved = relay.checkpoint().unwrap();
    let mut restored = Relay::restore(&saved).unwrap();
    assert_eq!(saved, restored.checkpoint().unwrap());

    restored.input(id(1), &wire_frame[split..]).unwrap();
    let actions = restored.take_actions();
    assert_eq!(actions.len(), 1);
    let super::super::Action::Send { connection, bytes } = &actions[0] else {
        panic!("expected send action");
    };
    assert_eq!(*connection, id(2));
    let mut decoder = FrameDecoder::default();
    decoder.push(bytes);
    let forwarded = decoder.next_frame().unwrap().unwrap();
    assert_eq!(forwarded.kind, FrameKind::Lsa);
    assert_eq!(decode_extended_lsa(&forwarded.payload).unwrap(), ext);
}

#[test]
fn live_names_connection_and_lsdb_survive_checkpoint_for_late_joiner_dbd() {
    use crate::routing::{
        ExtendedLsaData, LsaData, decode_extended_lsa, encode_extended_dbd, encode_extended_lsa,
    };

    let mut relay = Relay::new(1, 3);
    relay.connect(id(1), None).unwrap();
    deliver(&mut relay, id(1), &hello_caps(2, true, true));
    relay.take_actions();

    let opaque = vec![0x01, 0x02, 0xfe, 0xff, 0x4e, 0x4d];
    let ext = ExtendedLsaData {
        base: LsaData {
            origin: 10,
            incarnation: 4,
            seq: 2,
            neighbors: vec![2],
            routes: vec!["chat".into()],
            endpoints: vec!["wss://node10.example:443/ws".into()],
        },
        names_record: Some(opaque.clone()),
    };
    deliver(
        &mut relay,
        id(1),
        &Relay::frame(FrameKind::Lsa, encode_extended_lsa(&ext).unwrap()),
    );
    relay.take_actions();

    let saved = relay.checkpoint().unwrap();
    let mut restored = Relay::restore(&saved).unwrap();
    assert!(restored.conns.get(&id(1)).unwrap().names);

    // Connect late joiner on slot 2 and sync via DBD.
    restored.connect(id(2), None).unwrap();
    deliver(&mut restored, id(2), &hello_caps(3, true, true));
    restored.take_actions();
    deliver(
        &mut restored,
        id(2),
        &Relay::frame(FrameKind::Dbd, encode_extended_dbd(&[])),
    );
    let synced = restored.take_actions();
    let mut found = None;
    for action in synced {
        if let super::super::Action::Send { connection, bytes } = action
            && connection == id(2)
        {
            let mut d = FrameDecoder::default();
            d.push(&bytes);
            let frame = d.next_frame().unwrap().unwrap();
            if frame.kind == FrameKind::Lsa
                && let Some(decoded) = decode_extended_lsa(&frame.payload)
                && decoded.base.origin == 10
            {
                found = Some(decoded);
            }
        }
    }
    assert_eq!(found, Some(ext));
}

#[test]
fn malformed_v2_checkpoints_fail_closed() {
    use crate::routing::{
        ExtendedLsaData, LsaData, MAX_LSA_NAMES_RECORD, encode_extended_lsa, encode_lsa,
    };

    // Build a valid V2 checkpoint with one Mesh peer (node 2, endpoints=true, names=true).
    let mut relay = Relay::new(1, 2);
    relay.connect(id(1), None).unwrap();
    deliver(&mut relay, id(1), &hello_caps(2, true, true));
    relay.take_actions();
    let valid = relay.checkpoint().unwrap();
    assert_eq!(&valid[..8], MAGIC_V2);

    // 1. Truncated bytes at every prefix.
    for end in 0..valid.len() {
        assert!(matches!(
            Relay::restore(&valid[..end]),
            Err(CheckpointError::Invalid)
        ));
    }

    // 2. Bad magic versions (0 and 3).
    for ver in [0u8, 3u8] {
        let mut bad_ver = valid.clone();
        bad_ver[4] = ver;
        assert!(matches!(
            Relay::restore(&bad_ver),
            Err(CheckpointError::Invalid)
        ));
    }

    // Helper to build a custom V2 snapshot from raw parts so we can inject exact invariant violations.
    let build_v2 =
        |lsa_blobs: &[&[u8]], tag: u8, peer: u16, endpoints: bool, names: bool, next_conv: u32| {
            let mut out = Vec::new();
            out.extend_from_slice(MAGIC_V2);
            out.extend_from_slice(&1u16.to_le_bytes()); // node_id
            out.extend_from_slice(&2u64.to_le_bytes()); // incarnation
            out.extend_from_slice(&2u64.to_le_bytes()); // seq
            out.extend_from_slice(&1u32.to_le_bytes()); // 1 generation
            out.extend_from_slice(&1u64.to_le_bytes()); // slot 1
            out.extend_from_slice(&1u64.to_le_bytes()); // gen 1
            out.extend_from_slice(&u32::try_from(lsa_blobs.len()).unwrap().to_le_bytes());
            for blob in lsa_blobs {
                push_blob(&mut out, blob);
            }
            out.extend_from_slice(&1u32.to_le_bytes()); // 1 connection
            out.extend_from_slice(&1u64.to_le_bytes());
            out.extend_from_slice(&1u64.to_le_bytes());
            out.push(tag);
            out.extend_from_slice(&peer.to_le_bytes());
            out.push(u8::from(endpoints));
            out.push(u8::from(names));
            out.extend_from_slice(&next_conv.to_le_bytes());
            push_blob(&mut out, &[]);
            out.extend_from_slice(&0u32.to_le_bytes()); // 0 splices
            out
        };

    let own_clean = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 1,
            incarnation: 2,
            seq: 2,
            neighbors: vec![2],
            routes: vec![],
            endpoints: vec![],
        },
        names_record: None,
    })
    .unwrap();
    let own_no_neighbors = encode_lsa(1, 2, 2, &[], &[]);

    // 3. names=true with endpoints=false on Mesh.
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_clean], 2, 2, false, true, 1)),
        Err(CheckpointError::Invalid)
    ));
    // 4. names=true (or endpoints=true) on Pending (tag=0).
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_no_neighbors], 0, 0, true, true, 1)),
        Err(CheckpointError::Invalid)
    ));
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_no_neighbors], 0, 0, true, false, 1)),
        Err(CheckpointError::Invalid)
    ));
    // 5. names=true (or endpoints=true) on Dialing (tag=1).
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_no_neighbors], 1, 2, true, true, 1)),
        Err(CheckpointError::Invalid)
    ));
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_no_neighbors], 1, 2, true, false, 1)),
        Err(CheckpointError::Invalid)
    ));
    // 6. Own LSA carrying names_record.
    let own_with_nm = encode_extended_lsa(&ExtendedLsaData {
        base: LsaData {
            origin: 1,
            incarnation: 2,
            seq: 2,
            neighbors: vec![2],
            routes: vec![],
            endpoints: vec![],
        },
        names_record: Some(vec![1, 2, 3]),
    })
    .unwrap();
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_with_nm], 2, 2, true, true, 1)),
        Err(CheckpointError::Invalid)
    ));
    // 7. Empty NM trailer (len=0) on remote LSA.
    let mut empty_nm = encode_lsa(9, 1, 1, &[1], &[]);
    empty_nm.extend_from_slice(b"NM\x01");
    empty_nm.extend_from_slice(&0u16.to_le_bytes());
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_clean, &empty_nm], 2, 2, true, true, 1)),
        Err(CheckpointError::Invalid)
    ));
    // 8. Oversized NM trailer (len=MAX_LSA_NAMES_RECORD + 1) on remote LSA.
    let mut oversized_nm = encode_lsa(9, 1, 1, &[1], &[]);
    oversized_nm.extend_from_slice(b"NM\x01");
    oversized_nm.extend_from_slice(
        &u16::try_from(MAX_LSA_NAMES_RECORD + 1)
            .unwrap()
            .to_le_bytes(),
    );
    oversized_nm.resize(oversized_nm.len() + MAX_LSA_NAMES_RECORD + 1, 0x55);
    assert!(matches!(
        Relay::restore(&build_v2(&[&own_clean, &oversized_nm], 2, 2, true, true, 1)),
        Err(CheckpointError::Invalid)
    ));
}
