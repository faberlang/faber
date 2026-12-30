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
