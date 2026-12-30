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
