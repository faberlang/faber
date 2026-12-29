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
fn deliver(relay: &mut Relay, id: ConnectionId, frame: RawFrame) {
    relay.input(id, &bytes(&frame)).unwrap();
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
    assert!(r.take_actions().is_empty());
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
        deliver(&mut r, id(slot), hello((slot + 1) as u16));
    }
    r.take_actions();
    deliver(
        &mut r,
        id(2),
        Relay::frame(
            FrameKind::Lsa,
            encode_lsa(3, 1, 1, &[1], &["service".into()]),
        ),
    );
    r.take_actions();
    let mut open = Relay::frame(FrameKind::Open, vec![42]);
    open.route = "service".into();
    open.ttl = 3;
    open.conv_id = 9;
    deliver(&mut r, id(1), open);
    let forwarded = frames(r.take_actions());
    assert_eq!(forwarded.len(), 1);
    assert_eq!(forwarded[0].0, id(2));
    assert_eq!(forwarded[0].1.ttl, 2);
    let out_conv = forwarded[0].1.conv_id;
    let mut done = Relay::frame(FrameKind::Done, vec![]);
    done.conv_id = 9;
    deliver(&mut r, id(1), done);
    r.take_actions();
    assert_eq!(r.splices.len(), 2);
    let mut item = Relay::frame(FrameKind::Item, vec![5]);
    item.flags = FLAG_END_STREAM;
    item.conv_id = out_conv;
    deliver(&mut r, id(2), item);
    let result = frames(r.take_actions());
    assert_eq!(result[0].1.conv_id, 9);
    assert!(r.splices.is_empty());
    let mut open = Relay::frame(FrameKind::Open, vec![]);
    open.route = "service".into();
    open.ttl = 2;
    open.conv_id = 11;
    deliver(&mut r, id(1), open);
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
