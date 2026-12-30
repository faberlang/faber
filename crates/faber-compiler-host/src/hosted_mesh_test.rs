use super::*;
use crate::agent_address::MessageKind;
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::json;
use std::time::{Duration, Instant};

struct Relay(i64);
fn public_key(seed: &[u8; 32]) -> [u8; 32] {
    Ed25519KeyPair::from_seed_unchecked(seed)
        .unwrap()
        .public_key()
        .as_ref()
        .try_into()
        .unwrap()
}
impl Drop for Relay {
    fn drop(&mut self) {
        drop(leaf("mesh:stop_node", &[Arg::Int(self.0)]));
    }
}

fn link(node: i64, peer: u16, addr: &str) {
    assert!(matches!(
        leaf(
            "mesh:add_link",
            &[
                Arg::Int(node),
                Arg::Int(i64::from(peer)),
                Arg::Str(addr.into()),
                Arg::Nil,
                Arg::Nil
            ]
        )
        .unwrap(),
        Reply::Bool(true)
    ));
}
fn route_ready(node: i64, route: &str, hops: i64) -> bool {
    let Ok(snapshot) = leaf("mesh:routes", &[Arg::Int(node)]) else {
        return false;
    };
    let Some(Reply::List(rows)) = field(&snapshot, "routes") else {
        return false;
    };
    rows.iter()
        .any(|row| text(row, "route") == Some(route) && integer(row, "hops") == Some(hops))
}
fn pump(
    a: &mut HostedMesh,
    b: &mut HostedMesh,
    predicate: impl Fn(&HostedMesh, &HostedMesh) -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(4);
    while !predicate(a, b) {
        assert!(Instant::now() < deadline, "mesh progress timed out");
        a.poll(5).unwrap();
        b.poll(5).unwrap();
    }
}
fn envelope(origin: &AgentAddress, destination: &AgentAddress, id: &str) -> AgentEnvelope {
    AgentEnvelope {
        origin: origin.clone(),
        destination: destination.clone(),
        conversation: "conversation".into(),
        request: id.into(),
        kind: MessageKind::Request,
        tool_call_id: Some("provider-1".into()),
        payload: json!({"message": id}),
    }
}

#[test]
fn hosted_mesh_relay_multiplex_and_bounds() {
    let a_id = RuntimeId::generate().unwrap();
    let b_id = RuntimeId::generate().unwrap();
    let c_id = RuntimeId::generate().unwrap();
    let a1 = AgentAddress::new(
        a_id.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let a2 = AgentAddress::new(
        a_id.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let b1 = AgentAddress::new(
        b_id.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let b2 = AgentAddress::new(
        b_id.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let c1 = AgentAddress::new(
        c_id.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let limits = MeshLimits {
        queued_per_session: 1,
        queued_per_peer: 2,
        queued_global: 2,
        rpc_per_peer: 3,
        rpc_global: 3,
    };
    // Fixture-only trust: both endpoints and relay are controlled by this test.
    let ga = PeerGrant {
        local_runtime: a_id.clone(),
        origins: vec![b1.clone(), b2.clone()],
        destinations: vec![a1.clone(), a2.clone()],
    };
    let gb = PeerGrant {
        local_runtime: b_id.clone(),
        origins: vec![a1.clone(), a2.clone(), c1.clone()],
        destinations: vec![b1.clone(), b2.clone()],
    };
    let (ak, bk, ck) = ([1; 32], [2; 32], [3; 32]);
    let ai = MeshIdentity::new(a_id.clone(), &ak, vec![(b_id.clone(), public_key(&bk))]).unwrap();
    let bi = MeshIdentity::new(
        b_id.clone(),
        &bk,
        vec![
            (a_id.clone(), public_key(&ak)),
            (c_id.clone(), public_key(&ck)),
        ],
    )
    .unwrap();
    let ci = MeshIdentity::new(c_id.clone(), &ck, vec![(b_id.clone(), public_key(&bk))]).unwrap();
    let mut a = HostedMesh::start_authenticated(
        a_id.clone(),
        301,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        ga,
        ai,
        limits,
    )
    .unwrap();
    let cg = PeerGrant {
        local_runtime: c_id.clone(),
        origins: vec![],
        destinations: vec![],
    };
    let mut c =
        HostedMesh::start_authenticated(c_id, 304, "tcp://127.0.0.1:0", Arg::Nil, cg, ci, limits)
            .unwrap();
    let mut b = HostedMesh::start_authenticated(
        b_id.clone(),
        303,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        gb,
        bi,
        MeshLimits {
            rpc_global: 6,
            ..limits
        },
    )
    .unwrap();
    let relay = match leaf(
        "mesh:start_node",
        &[
            Arg::Int(302),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Strs(vec![]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    )
    .unwrap()
    {
        Reply::Int(node) => Relay(node),
        _ => panic!("relay"),
    };
    let relay_addr = match leaf("mesh:addr", &[Arg::Int(relay.0)]).unwrap() {
        Reply::Str(addr) => addr,
        _ => panic!("relay addr"),
    };
    a.link(302, &relay_addr, Arg::Nil, Arg::Nil).unwrap();
    b.link(302, &relay_addr, Arg::Nil, Arg::Nil).unwrap();
    link(relay.0, 301, a.endpoint());
    link(relay.0, 303, b.endpoint());
    c.link(303, b.endpoint(), Arg::Nil, Arg::Nil).unwrap();
    b.link(304, c.endpoint(), Arg::Nil, Arg::Nil).unwrap();
    c.register(c1.handle).unwrap();
    for (service, addr) in [(&mut a, &a1), (&mut b, &b1)] {
        assert_eq!(service.register(addr.handle).unwrap(), *addr);
    }
    a.register(a2.handle).unwrap();
    b.register(b2.handle).unwrap();
    let deadline = Instant::now() + Duration::from_secs(4);
    while !route_ready(a.node, &HostedMesh::route(&b_id), 2)
        || !route_ready(b.node, &HostedMesh::route(&a_id), 2)
        || !route_ready(c.node, &HostedMesh::route(&b_id), 1)
    {
        assert!(Instant::now() < deadline, "routes did not converge");
        std::thread::sleep(Duration::from_millis(10));
    }
    let ra = a.send(&envelope(&a1, &b1, "a-to-b")).unwrap();
    let rb = b.send(&envelope(&b2, &a2, "b-to-a")).unwrap();
    pump(&mut a, &mut b, |a, b| {
        a.pending[&ra].completion.is_some() && b.pending[&rb].completion.is_some()
    });
    assert_eq!(a.take_completion(ra).unwrap().hops, 2);
    assert_eq!(b.take_completion(rb).unwrap().hops, 2);
    assert_eq!(b.queued_global, 1);
    assert_eq!(b.queued_by_peer.get(&a_id), Some(&1));
    assert_eq!(b.receive(b1.handle).unwrap().envelope.request, "a-to-b");
    assert_eq!(b.queued_global, 0);
    assert!(b.queued_by_peer.is_empty());
    assert_eq!(a.receive(a2.handle).unwrap().envelope.request, "b-to-a");
    // Synthetic payloads traverse the same signature, grant and replay checks.
    let proof = a
        .identity
        .as_ref()
        .unwrap()
        .seal(&b_id, &envelope(&a1, &b1, "proof").encode().unwrap())
        .unwrap();
    let event = |bytes: Vec<u8>| Reply::Map(vec![("payload".into(), Reply::Bytes(bytes))]);
    b.accept(&event(proof.clone()), &mut |_| Ok(())).unwrap();
    assert!(b.accept(&event(proof.clone()), &mut |_| Ok(())).is_err());
    assert_eq!(b.receive(b1.handle).unwrap().envelope.request, "proof");
    let mut modified = proof;
    let last = modified.len() - 1;
    modified[last] ^= 1;
    assert!(b.accept(&event(modified), &mut |_| Ok(())).is_err());
    let forged = c
        .identity
        .as_ref()
        .unwrap()
        .seal(&b_id, &envelope(&a1, &b1, "foreign").encode().unwrap())
        .unwrap();
    assert!(b.accept(&event(forged), &mut |_| Ok(())).is_err());
    let wrong = a
        .identity
        .as_ref()
        .unwrap()
        .seal(
            &b_id,
            &envelope(&a1, &a2, "wrong-recipient").encode().unwrap(),
        )
        .unwrap();
    assert!(b.accept(&event(wrong), &mut |_| Ok(())).is_err());
    assert!(b.unregister(b1.handle));
    assert!(!b.unregister(b1.handle));
    b.register(b1.handle).unwrap();
    let first = a.send(&envelope(&a1, &b1, "first")).unwrap();
    let full = a.send(&envelope(&a1, &b1, "full")).unwrap();
    let other = a.send(&envelope(&a2, &b2, "other")).unwrap();
    assert!(a.send(&envelope(&a1, &b2, "rpc-full")).is_err());
    pump(&mut a, &mut b, |a, _| {
        [first, full, other]
            .iter()
            .all(|id| a.pending[id].completion.is_some())
    });
    assert!(a.take_completion(first).unwrap().ok);
    assert!(!a.take_completion(full).unwrap().ok);
    assert!(a.take_completion(other).unwrap().ok);
    assert_eq!(b.receive(b1.handle).unwrap().envelope.request, "first");
    assert_eq!(b.receive(b2.handle).unwrap().envelope.request, "other");
    // Hold three requests in the reactor without polling the receiver. A
    // fourth must be refused by the reactor itself, before the host drains it.
    let held = [
        a.send(&envelope(&a1, &b1, "held-1")).unwrap(),
        a.send(&envelope(&a1, &b1, "held-2")).unwrap(),
        a.send(&envelope(&a2, &b1, "held-3")).unwrap(),
    ];
    let overflow = 99_999;
    a.pending.insert(
        overflow,
        Pending {
            peer: b_id.clone(),
            owner: Some(a1.handle),
            completion: None,
        },
    );
    leaf(
        "mesh:call_async",
        &[
            Arg::Int(a.node),
            Arg::Int(overflow),
            Arg::Str(HostedMesh::route(&b_id)),
            Arg::Bytes(envelope(&a2, &b2, "overflow").encode().unwrap()),
        ],
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(4);
    while a.pending[&overflow].completion.is_none() {
        assert!(
            Instant::now() < deadline,
            "reactor admission did not refuse overload"
        );
        a.poll(10).unwrap();
    }
    let overflow_result = a.take_completion(overflow).unwrap();
    assert!(!overflow_result.ok);
    assert_eq!(
        overflow_result.error.as_deref(),
        Some("hosted_inbound_limit")
    );
    let served_before = integer(
        &leaf("mesh:stats", &[Arg::Int(b.node)]).unwrap(),
        "local_served",
    )
    .unwrap();
    let unrelated = c.send(&envelope(&c1, &b2, "unrelated")).unwrap();
    let deadline = Instant::now() + Duration::from_secs(4);
    while integer(
        &leaf("mesh:stats", &[Arg::Int(b.node)]).unwrap(),
        "local_served",
    )
    .unwrap()
        == served_before
    {
        assert!(Instant::now() < deadline, "unrelated peer was not admitted");
        std::thread::sleep(Duration::from_millis(5));
    }
    pump(&mut a, &mut b, |a, _| {
        held.iter().all(|id| a.pending[id].completion.is_some())
    });
    pump(&mut c, &mut b, |c, _| {
        c.pending[&unrelated].completion.is_some()
    });
    assert!(c.take_completion(unrelated).unwrap().ok);
    for id in held {
        a.take_completion(id).unwrap();
    }
    b.receive(b1.handle).unwrap();
    assert_eq!(b.receive(b2.handle).unwrap().envelope.request, "unrelated");
    let saved = b.grant.take();
    let denied = a.send(&envelope(&a1, &b1, "denied")).unwrap();
    pump(&mut a, &mut b, |a, _| {
        a.pending[&denied].completion.is_some()
    });
    assert!(!a.take_completion(denied).unwrap().ok);
    assert!(b.receive(b1.handle).is_none());
    b.grant = saved;
    let completed = a.send(&envelope(&a1, &b1, "depart-completed")).unwrap();
    pump(&mut a, &mut b, |a, _| {
        a.pending[&completed].completion.is_some()
    });
    assert_eq!(b.queued_global, 1);
    assert_eq!(b.queued_by_peer.get(&a_id), Some(&1));
    assert!(b.unregister(b1.handle));
    assert_eq!(b.queued_global, 0);
    assert!(b.queued_by_peer.is_empty());
    b.register(b1.handle).unwrap();
    assert!(a.unregister(a1.handle));
    assert!(a.take_completion(completed).is_none());
    a.register(a1.handle).unwrap();

    let in_flight = a.send(&envelope(&a1, &b1, "depart-in-flight")).unwrap();
    assert!(a.unregister(a1.handle));
    assert!(a.pending.contains_key(&in_flight));
    assert!(a.pending[&in_flight].owner.is_none());
    a.register(a1.handle).unwrap();
    assert!(a.take_completion(in_flight).is_none());
    pump(&mut a, &mut b, |a, _| !a.pending.contains_key(&in_flight));
    assert!(a.take_completion(in_flight).is_none());
    assert_eq!(
        b.receive(b1.handle).unwrap().envelope.request,
        "depart-in-flight"
    );
    drop(a);
    drop(b);
    drop(c);
    assert!(matches!(
        leaf("mesh:addr", &[Arg::Int(relay.0)]),
        Ok(Reply::Str(_))
    ));
    drop(relay);
}
