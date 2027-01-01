use super::*;
use faber_channel_wire::protocol::Value;

#[test]
fn synthetic_route_formatting_and_strict_parsing() {
    assert_eq!(internal_delivery_route(0, 0), "@faber/mesh-node-0:i0");
    assert_eq!(internal_delivery_route(7, 3), "@faber/mesh-node-7:i3");
    assert_eq!(
        internal_delivery_route(u16::MAX, u64::MAX),
        "@faber/mesh-node-65535:i18446744073709551615"
    );

    assert!(is_reserved_internal_delivery_route("@faber/mesh-node-"));
    assert!(is_reserved_internal_delivery_route("@faber/mesh-node-7:i3"));
    assert!(is_reserved_internal_delivery_route("@faber/mesh-node-bad"));
    assert!(!is_reserved_internal_delivery_route("@faber/mesh-node"));
    assert!(!is_reserved_internal_delivery_route("@mesh/n7:work.echo"));
    assert!(!is_reserved_internal_delivery_route("work.echo"));

    assert_eq!(
        parse_internal_delivery_route("@faber/mesh-node-0:i0"),
        Some((0, 0))
    );
    assert_eq!(
        parse_internal_delivery_route("@faber/mesh-node-7:i3"),
        Some((7, 3))
    );
    assert_eq!(
        parse_internal_delivery_route("@faber/mesh-node-65535:i18446744073709551615"),
        Some((u16::MAX, u64::MAX))
    );

    let rejected = [
        "",
        "work.echo",
        "@faber/mesh-node-",
        "@faber/mesh-node-7",
        "@faber/mesh-node-7:3",
        "@faber/mesh-node-7:i",
        "@faber/mesh-node-:i3",
        "@faber/mesh-node-07:i3",
        "@faber/mesh-node-7:i03",
        "@faber/mesh-node-00:i0",
        "@faber/mesh-node-7:i00",
        "@faber/mesh-node-+7:i3",
        "@faber/mesh-node-7:i+3",
        "@faber/mesh-node--7:i3",
        "@faber/mesh-node-7:i-3",
        "@faber/mesh-node- 7:i3",
        "@faber/mesh-node-7:i3 ",
        "@faber/mesh-node-7:i3:extra",
        "@faber/mesh-node-7:i3/op",
        "@faber/mesh-node-65536:i3",
        "@faber/mesh-node-7:i18446744073709551616",
    ];
    for candidate in rejected {
        assert_eq!(
            parse_internal_delivery_route(candidate),
            None,
            "expected malformed route {candidate:?} to be rejected"
        );
    }
}

#[test]
fn opening_envelope_round_trips_full_u64_incarnation_and_rejects_invalid_and_nested() {
    let payload = Value::Map(vec![
        ("msg".to_owned(), Value::Str("hello".to_owned())),
        ("raw".to_owned(), Value::Bytes(vec![1, 2, 3])),
        (
            "items".to_owned(),
            Value::List(vec![Value::Int(-9), Value::Bool(true), Value::Nil]),
        ),
    ]);
    let wrapped = wrap_named_open(u16::MAX, u64::MAX, "work.echo", payload.clone()).unwrap();
    assert!(is_named_open_envelope(&wrapped));
    assert!(!is_named_open_envelope(&payload));

    let (op, unwrapped) = unwrap_named_open(&wrapped, u16::MAX, u64::MAX).unwrap();
    assert_eq!(op, "work.echo");
    assert_eq!(unwrapped, payload);

    // Reject empty or reserved inner operations and nested envelopes.
    assert_eq!(
        wrap_named_open(2, 5, "", payload.clone()),
        Err(DeliveryError::Malformed)
    );
    assert_eq!(
        wrap_named_open(2, 5, "@faber/mesh-node-2:i5", payload.clone()),
        Err(DeliveryError::NestedWrapper)
    );
    assert_eq!(
        wrap_named_open(2, 5, "@faber/mesh-node-anything", payload),
        Err(DeliveryError::NestedWrapper)
    );
    assert_eq!(
        wrap_named_open(2, 5, "work.echo", wrapped.clone()),
        Err(DeliveryError::NestedWrapper)
    );

    // Target mismatches.
    assert_eq!(
        unwrap_named_open(&wrapped, 1, u64::MAX),
        Err(DeliveryError::WrongNodeId)
    );
    assert_eq!(
        unwrap_named_open(&wrapped, u16::MAX, u64::MAX - 1),
        Err(DeliveryError::StaleIncarnation)
    );

    // Structural rejections: wrong kind, wrong version, missing/extra/duplicate keys, bad inc bytes.
    assert_eq!(
        unwrap_named_open(&Value::Str("not-a-map".to_owned()), u16::MAX, u64::MAX),
        Err(DeliveryError::Malformed)
    );

    let mut wrong_version = wrapped.clone();
    if let Value::Map(entries) = &mut wrong_version {
        for (k, v) in entries {
            if k == "v" {
                *v = Value::Int(2);
            }
        }
    }
    assert_eq!(
        unwrap_named_open(&wrong_version, u16::MAX, u64::MAX),
        Err(DeliveryError::Malformed)
    );

    let mut wrong_kind = wrapped.clone();
    if let Value::Map(entries) = &mut wrong_kind {
        for (k, v) in entries {
            if k == "kind" {
                *v = Value::Str("other".to_owned());
            }
        }
    }
    assert_eq!(
        unwrap_named_open(&wrong_kind, u16::MAX, u64::MAX),
        Err(DeliveryError::Malformed)
    );

    let mut extra_field = wrapped.clone();
    if let Value::Map(entries) = &mut extra_field {
        entries.push(("extra".to_owned(), Value::Int(1)));
    }
    assert_eq!(
        unwrap_named_open(&extra_field, u16::MAX, u64::MAX),
        Err(DeliveryError::Malformed)
    );

    let mut dup_field = wrapped.clone();
    if let Value::Map(entries) = &mut dup_field {
        entries.pop();
        entries.push(("v".to_owned(), Value::Int(1)));
    }
    assert_eq!(
        unwrap_named_open(&dup_field, u16::MAX, u64::MAX),
        Err(DeliveryError::Malformed)
    );

    let mut bad_inc_len = wrapped.clone();
    if let Value::Map(entries) = &mut bad_inc_len {
        for (k, v) in entries {
            if k == "incarnation" {
                *v = Value::Bytes(vec![0, 1, 2]);
            }
        }
    }
    assert_eq!(
        unwrap_named_open(&bad_inc_len, u16::MAX, u64::MAX),
        Err(DeliveryError::Malformed)
    );

    let mut nested_inner_route = wrapped.clone();
    if let Value::Map(entries) = &mut nested_inner_route {
        for (k, v) in entries {
            if k == "route" {
                *v = Value::Str("@faber/mesh-node-3:i9".to_owned());
            }
        }
    }
    assert_eq!(
        unwrap_named_open(&nested_inner_route, u16::MAX, u64::MAX),
        Err(DeliveryError::NestedWrapper)
    );

    let mut nested_inner_payload = wrapped;
    if let Value::Map(entries) = &mut nested_inner_payload {
        for (k, v) in entries {
            if k == "payload" {
                *v = Value::Map(vec![(
                    "kind".to_owned(),
                    Value::Str(NAMED_OPEN_ENVELOPE_KIND.to_owned()),
                )]);
            }
        }
    }
    assert_eq!(
        unwrap_named_open(&nested_inner_payload, u16::MAX, u64::MAX),
        Err(DeliveryError::NestedWrapper)
    );

    // Static, non-sensitive error tags.
    assert_eq!(
        DeliveryError::Malformed.as_error_str(),
        "malformed_named_open"
    );
    assert_eq!(
        DeliveryError::NestedWrapper.as_error_str(),
        "nested_named_open"
    );
    assert_eq!(
        DeliveryError::StaleIncarnation.as_error_str(),
        "stale_incarnation"
    );
    assert_eq!(DeliveryError::WrongNodeId.as_error_str(), "wrong_node_id");
    assert_eq!(
        DeliveryError::NamingDisabled.as_error_str(),
        "naming_disabled"
    );
    assert_eq!(
        DeliveryError::MissingLocalOperation.as_error_str(),
        "missing_local_operation"
    );
    assert_eq!(DeliveryError::NoRoute.as_error_str(), "no_route");
}

#[cfg(unix)]
mod node_tests {
    use super::*;
    use crate::TEST_LOCK;
    use crate::channel::transport::{ResolvedEndpoint, TransportStream};
    use crate::mesh::names::auth::NameTrustConfig;
    use crate::mesh::names::publish::NamePublishError;
    use crate::mesh::node::{
        InboundLimits, NodeState, spawn_node_instance, spawn_node_instance_with_options,
    };
    use crate::mesh::tests::{add_bidirectional_link_ids, find_route_entry, query_routes};
    use crate::mesh::types::{
        BestRoute, CALL_TTL, NodeCmd, NodeConn, NodeConnRole, NodeHandle, OutboundReplySink,
    };
    use faber_channel_wire::protocol::{
        FLAG_END_STREAM, FrameDecoder, FrameKind, RawFrame, decode_value, encode_raw_frame,
        encode_value_vec,
    };
    use faber_channel_wire::reactor::Event;
    use faber_channel_wire::relay::{Action, ConnectionId, Relay};
    use faber_channel_wire::routing::{ExtendedLsaData, LsaData, encode_extended_lsa, fnv1a_64};
    use ring::rand::{SecureRandom, SystemRandom};
    use ring::signature::{self, KeyPair};
    use std::collections::BTreeMap;
    use std::io::{self, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    fn random_bytes_32() -> [u8; 32] {
        let mut bytes = [0u8; 32];
        SystemRandom::new().fill(&mut bytes).unwrap();
        bytes
    }

    fn random_non_zero_key() -> [u8; 32] {
        loop {
            let key = random_bytes_32();
            if key.iter().any(|&b| b != 0) {
                return key;
            }
        }
    }

    fn generate_identity() -> ([u8; 32], [u8; 32]) {
        let seed = random_bytes_32();
        let kp = signature::Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let pubkey: [u8; 32] = kp.public_key().as_ref().try_into().unwrap();
        (seed, pubkey)
    }

    struct MeshKeyring {
        scope_id: String,
        epoch: u64,
        directory_key: [u8; 32],
        seeds: BTreeMap<u16, [u8; 32]>,
        pins: BTreeMap<u16, [u8; 32]>,
    }

    impl MeshKeyring {
        fn new(scope_id: &str, epoch: u64, origins: &[u16]) -> Self {
            let directory_key = random_non_zero_key();
            let mut seeds = BTreeMap::new();
            let mut pins = BTreeMap::new();
            for &origin in origins {
                let (seed, pubkey) = generate_identity();
                seeds.insert(origin, seed);
                pins.insert(origin, pubkey);
            }
            Self {
                scope_id: scope_id.to_owned(),
                epoch,
                directory_key,
                seeds,
                pins,
            }
        }

        fn config_for(&self, origin: u16) -> NameTrustConfig {
            NameTrustConfig {
                scope_id: self.scope_id.clone(),
                epoch: self.epoch,
                local_origin: origin,
                signing_seed: *self.seeds.get(&origin).unwrap(),
                directory_key: self.directory_key,
                pins: self.pins.clone(),
            }
        }
    }

    fn test_node(my_id: u16) -> (tempfile::TempDir, NodeState) {
        let dir = tempfile::Builder::new()
            .prefix("mesh-delivery-")
            .tempdir_in("/tmp")
            .unwrap();
        let sock = dir.path().join("n.sock").to_string_lossy().into_owned();
        let state = NodeState::new_for_test(my_id, &ResolvedEndpoint::Unix(sock)).unwrap();
        (dir, state)
    }

    fn attach_peer_link(state: &mut NodeState, peer_id: u16) -> UnixStream {
        let (local, remote) = UnixStream::pair().unwrap();
        local.set_nonblocking(true).unwrap();
        remote.set_nonblocking(true).unwrap();
        let cid = state.next_conn_id;
        state.next_conn_id = state.next_conn_id.saturating_add(1);
        state
            .reactor
            .add_read(std::os::unix::io::AsRawFd::as_raw_fd(&local), cid)
            .unwrap();
        let mut conn = NodeConn::new(
            cid,
            TransportStream::Unix(local),
            NodeConnRole::Mesh {
                peer_id,
                handshake_done: true,
            },
        );
        conn.lsa_endpoints = true;
        conn.lsa_names = true;
        conn.init_parity(state.my_id, peer_id);
        state.register_conn(conn);
        state.peer_to_conn.insert(peer_id, cid);
        state.mark_my_lsa_dirty();
        remote
    }

    fn make_lsa_bytes(
        origin: u16,
        incarnation: u64,
        seq: u64,
        neighbors: &[u16],
        routes: &[&str],
    ) -> Vec<u8> {
        encode_extended_lsa(&ExtendedLsaData {
            base: LsaData {
                origin,
                incarnation,
                seq,
                neighbors: neighbors.to_vec(),
                routes: routes.iter().map(|r| (*r).to_owned()).collect(),
                endpoints: Vec::new(),
            },
            names_record: None,
        })
        .unwrap()
    }

    fn send_wire_frame(stream: &mut UnixStream, frame: &RawFrame) {
        let mut bytes = Vec::new();
        encode_raw_frame(frame, &mut bytes).unwrap();
        stream.write_all(&bytes).unwrap();
    }

    fn pump_node_once(state: &mut NodeState, evs: &mut Vec<Event>, timeout_ms: u64) {
        state.fire_expired_timers(Instant::now());
        if state.reactor.wait(evs, Some(timeout_ms)).is_ok() {
            for ev in evs.drain(..) {
                if ev.token == crate::mesh::types::TOKEN_LISTENER {
                    state.accept_pending();
                    continue;
                }
                let cid = ev.token;
                if let Some(NodeConnRole::ConnectingMesh { peer_id, addr_idx }) =
                    state.conns.get(&cid).map(|c| c.role.clone())
                {
                    if ev.is_writable() || ev.is_hup() || ev.is_readable() {
                        state.finish_connecting_mesh(cid, peer_id, addr_idx);
                        state.drain_pending_drops();
                    }
                    continue;
                }
                if ev.is_readable() {
                    state.read_conn(cid);
                    state.drain_pending_drops();
                }
                if ev.is_writable() && state.conns.contains_key(&cid) {
                    state.flush_conn(cid);
                    state.drain_pending_drops();
                }
                if ev.is_hup() && state.conns.contains_key(&cid) {
                    state.read_conn(cid);
                    state.drain_pending_drops();
                    if state.conns.contains_key(&cid) {
                        state.drop_conn(cid);
                        state.drain_pending_drops();
                    }
                }
            }
        }
        state.drain_buffered_reads();
        state.drain_pending_drops();
        state.flush_ls_updates(false);
        state.fire_expired_timers(Instant::now());
    }

    fn pump_until(
        state: &mut NodeState,
        timeout: Duration,
        mut pred: impl FnMut(&mut NodeState) -> bool,
    ) {
        let deadline = Instant::now() + timeout;
        let mut evs = Vec::with_capacity(64);
        while Instant::now() < deadline {
            if pred(state) {
                return;
            }
            pump_node_once(state, &mut evs, 5);
        }
        assert!(pred(state), "timed out waiting for NodeState condition");
    }

    fn cmd_configure(node: &NodeHandle, config: NameTrustConfig) {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::ConfigureNames { config, tx }));
        rx.recv().unwrap().unwrap();
    }

    fn cmd_set_names(node: &NodeHandle, primary: &str, aliases: &[&str]) {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::SetNames {
            primary: primary.to_owned(),
            aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
            tx,
        }));
        rx.recv().unwrap().unwrap();
    }

    fn cmd_disable_names(node: &NodeHandle) -> bool {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::DisableNames { tx }));
        rx.recv().unwrap()
    }

    fn query_stats_live(node: &NodeHandle) -> Value {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::Stats { tx }));
        rx.recv().unwrap()
    }

    fn drain_events_from_state(state: &NodeState) -> Vec<Value> {
        let (lock, _) = &*state.events;
        let mut guard = lock.lock().unwrap();
        guard
            .drain(crate::mesh::types::MeshReadinessFilter::General, 64)
            .into_iter()
            .map(|ev| ev.value)
            .collect()
    }

    fn read_frames_nonblocking(
        stream: &mut UnixStream,
        decoder: &mut FrameDecoder,
    ) -> Vec<RawFrame> {
        let mut buf = [0u8; 4096];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => decoder.push(&buf[..n]),
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => panic!("unexpected read error: {err}"),
            }
        }
        let mut out = Vec::new();
        while let Some(frame) = decoder.next_frame().unwrap() {
            out.push(frame);
        }
        out
    }

    struct RawPeerSession {
        stream: UnixStream,
        decoder: FrameDecoder,
        evs: Vec<Event>,
        next_conv: u32,
    }

    impl RawPeerSession {
        fn new(stream: UnixStream) -> Self {
            Self {
                stream,
                decoder: FrameDecoder::default(),
                evs: Vec::new(),
                next_conv: 1,
            }
        }

        fn send_open_and_expect_error(
            &mut self,
            state: &mut NodeState,
            route: String,
            flags: u8,
            payload: Vec<u8>,
        ) -> String {
            let conv = self.next_conv;
            self.next_conv += 2;
            send_wire_frame(
                &mut self.stream,
                &RawFrame {
                    kind: FrameKind::Open,
                    flags,
                    ttl: CALL_TTL,
                    hops: 1,
                    conv_id: conv,
                    seq: 0,
                    deadline_ms: 0,
                    route,
                    payload,
                },
            );
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                pump_node_once(state, &mut self.evs, 5);
                for f in read_frames_nonblocking(&mut self.stream, &mut self.decoder) {
                    if f.kind == FrameKind::Error && f.conv_id == conv {
                        return decode_value(&f.payload)
                            .unwrap()
                            .as_str()
                            .unwrap()
                            .to_owned();
                    }
                }
            }
            panic!("expected Error frame for conv {conv}");
        }
    }

    #[test]
    fn enablement_aliases_disable_incarnation_rotation_and_guards() {
        let dir = tempfile::Builder::new()
            .prefix("mesh-delivery-guards-")
            .tempdir_in("/tmp")
            .unwrap();
        let reserved_sock = dir.path().join("bad.sock").to_string_lossy().into_owned();
        let startup_err = spawn_node_instance(
            1,
            ResolvedEndpoint::Unix(reserved_sock),
            vec!["@faber/mesh-node-1:i9".to_owned()],
            None,
            None,
        )
        .err()
        .expect("startup with reserved internal route must fail");
        assert_eq!(startup_err.kind(), io::ErrorKind::InvalidInput);

        let (_dir, mut state) = test_node(7);
        let keyring = MeshKeyring::new("guards", 1, &[7, 8]);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        // AddRoute / RemoveRoute / Call / Open reject reserved internal routes.
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::AddRoute {
            route: "@faber/mesh-node-7:i1".to_owned(),
            tx,
        });
        assert!(!rx.recv().unwrap());
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::AddRoute {
            route: "@faber/mesh-node-other".to_owned(),
            tx,
        });
        assert!(!rx.recv().unwrap());
        assert!(state.local_routes.is_empty());

        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::RemoveRoute {
            route: internal_delivery_route(7, state.my_incarnation),
            tx,
        });
        assert!(!rx.recv().unwrap());

        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::CallSync {
            route: internal_delivery_route(7, state.my_incarnation),
            payload: Value::Nil,
            tx,
        });
        assert_eq!(rx.recv().unwrap(), Err("no_route".to_owned()));

        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::Open {
            route: internal_delivery_route(7, state.my_incarnation),
            payload: Value::Nil,
            tx,
        });
        assert_eq!(rx.recv().unwrap(), Err("no_route".to_owned()));

        // Disabled state advertises no internal route.
        assert!(!state.names.is_enabled());
        assert!(
            !state
                .lsdb
                .get(&7)
                .unwrap()
                .routes
                .iter()
                .any(|r| is_reserved_internal_delivery_route(r))
        );

        // Enable naming -> marks LSA dirty, local best_routes has internal route, user snapshots hide it.
        state
            .configure_names_at(keyring.config_for(7), wall0)
            .unwrap();
        assert!(state.my_lsa_dirty_since.is_some());
        let expected_route = internal_delivery_route(7, state.my_incarnation);
        assert_eq!(
            state
                .best_routes
                .get(&expected_route)
                .map(|b| (b.origin, b.hops)),
            Some((7, 0))
        );
        assert!(!state.local_routes.contains_key(&expected_route));
        assert_eq!(state.build_stats_value().get_i64("routes_count"), Some(0));
        assert_eq!(
            state
                .build_routes_value()
                .get("routes")
                .and_then(Value::as_list),
            Some(&[][..])
        );

        // Set primary + multiple aliases -> LSA carries exactly ONE internal route; aliases never generate routes.
        state
            .names
            .set(
                "primary-7",
                &[
                    "alias-one".to_owned(),
                    "alias-two".to_owned(),
                    "alias-three".to_owned(),
                ],
            )
            .unwrap();
        state.mark_my_lsa_dirty();
        state.originate_my_lsa_at(None, t0, wall0);
        state.recompute_ls_routes_at(wall0);
        let lsa_routes = &state.lsdb.get(&7).unwrap().routes;
        assert_eq!(lsa_routes, &vec![expected_route.clone()]);

        // Incarnation bump via LSA self-conflict rotates the internal destination immediately.
        let old_inc = state.my_incarnation;
        let bump_lsa = make_lsa_bytes(7, old_inc + 4, 1, &[], &[]);
        state.handle_lsa_at(8, &bump_lsa, wall0 + 10);
        assert_eq!(state.my_incarnation, old_inc + 5);
        let rotated_route = internal_delivery_route(7, state.my_incarnation);
        assert!(!state.best_routes.contains_key(&expected_route));
        assert!(state.best_routes.contains_key(&rotated_route));
        state.originate_my_lsa_at(None, t0 + Duration::from_secs(1), wall0 + 1_000);
        assert_eq!(
            state.lsdb.get(&7).unwrap().routes,
            vec![rotated_route.clone()]
        );

        // Disable withdraws internal route from best_routes and subsequent LSAs.
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::DisableNames { tx });
        assert!(rx.recv().unwrap());
        assert!(!state.best_routes.contains_key(&rotated_route));
        state.originate_my_lsa_at(None, t0 + Duration::from_secs(2), wall0 + 2_000);
        assert_eq!(state.lsdb.get(&7).unwrap().routes, Vec::<String>::new());

        // Preexisting collision check fails ConfigureNames atomically without enabling naming.
        state.local_routes.insert(
            internal_delivery_route(7, state.my_incarnation),
            fnv1a_64("collision"),
        );
        let collision_err = state
            .configure_names_at(keyring.config_for(7), wall0 + 3_000)
            .unwrap_err();
        assert_eq!(
            collision_err,
            NamePublishError::InvalidConfig("internal delivery destination collision")
        );
        assert!(!state.names.is_enabled());
        state.local_routes.clear();

        state.best_routes.insert(
            internal_delivery_route(7, state.my_incarnation),
            BestRoute {
                next_hop: Some(8),
                origin: 8,
                sig_hash: 1,
                hops: 1,
                route_gen: state.route_gen,
            },
        );
        let foreign_collision = state
            .configure_names_at(keyring.config_for(7), wall0 + 4_000)
            .unwrap_err();
        assert_eq!(
            foreign_collision,
            NamePublishError::InvalidConfig("internal delivery destination collision")
        );
        assert!(!state.names.is_enabled());

        state.cleanup_listener();
    }

    #[test]
    fn router_rejects_spoofed_stale_and_malformed_internal_routes_in_remote_lsas() {
        let (_dir, mut state) = test_node(1);
        let _p2 = attach_peer_link(&mut state, 2);
        let wall0 = 1_700_000_000_000;
        state.originate_my_lsa_at(None, Instant::now(), wall0);

        let valid = internal_delivery_route(2, 50);
        let spoof_other = internal_delivery_route(3, 50);
        let spoof_self = internal_delivery_route(1, 50);
        let stale_inc = internal_delivery_route(2, 49);
        let malformed = "@faber/mesh-node-02:i50";

        let lsa2 = make_lsa_bytes(
            2,
            50,
            1,
            &[1],
            &[
                &valid,
                &spoof_other,
                &spoof_self,
                &stale_inc,
                malformed,
                "work.ok",
            ],
        );
        state.handle_lsa_at(2, &lsa2, wall0);
        state.recompute_ls_routes_at(wall0);

        assert_eq!(
            state.best_routes.get(&valid).map(|b| (b.origin, b.hops)),
            Some((2, 1))
        );
        assert!(state.best_routes.contains_key("work.ok"));
        assert!(!state.best_routes.contains_key(&spoof_other));
        assert!(!state.best_routes.contains_key(&spoof_self));
        assert!(!state.best_routes.contains_key(&stale_inc));
        assert!(!state.best_routes.contains_key(malformed));

        state.cleanup_listener();
    }

    #[test]
    fn multihop_named_delivery_bypasses_nearer_provider_without_decoding_and_preserves_anycast() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::mesh::reset_handles();

        let dir = tempfile::Builder::new()
            .prefix("mesh-delivery-multihop-")
            .tempdir_in("/tmp")
            .unwrap();
        let keyring = MeshKeyring::new("multihop", 1, &[1, 2, 3]);

        let sock_a = dir.path().join("a.sock").to_string_lossy().into_owned();
        let sock_b = dir.path().join("b.sock").to_string_lossy().into_owned();
        let sock_c = dir.path().join("c.sock").to_string_lossy().into_owned();

        // Live nodes B (2) and C (3) both offer `"work.echo"`.
        let node_b = spawn_node_instance_with_options(
            2,
            ResolvedEndpoint::Unix(sock_b.clone()),
            vec!["work.echo".to_owned()],
            None,
            None,
            Vec::new(),
            true,
            None,
        )
        .unwrap();
        let node_c = spawn_node_instance(
            3,
            ResolvedEndpoint::Unix(sock_c.clone()),
            vec!["work.echo".to_owned()],
            None,
            None,
        )
        .unwrap();

        cmd_configure(&node_b, keyring.config_for(2));
        cmd_set_names(&node_b, "relay-b", &["echo-host"]);
        cmd_configure(&node_c, keyring.config_for(3));
        cmd_set_names(&node_c, "target-c", &["worker-alias"]);

        add_bidirectional_link_ids(&node_b, 2, &sock_b, &node_c, 3, &sock_c);

        // Node A (1) as driven NodeState linked to B (A -- B -- C).
        let mut node_a = NodeState::new_for_test(1, &ResolvedEndpoint::Unix(sock_a)).unwrap();
        node_a
            .configure_names_at(keyring.config_for(1), crate::mesh::node::current_wall_ms())
            .unwrap();
        let (tx_link, rx_link) = mpsc::channel();
        node_a.handle_cmd(NodeCmd::AddLink {
            peer_id: 2,
            target: ResolvedEndpoint::Unix(sock_b),
            tls: None,
            headers: Vec::new(),
            tx: tx_link,
        });
        assert!(rx_link.recv().unwrap().unwrap());

        // Wait until A converges on both `"work.echo"` (nearest = B) and target-c's identity + internal route.
        let mut resolved_c = None;
        pump_until(&mut node_a, Duration::from_secs(5), |a| {
            let routes_ready = a
                .best_routes
                .get("work.echo")
                .is_some_and(|b| b.origin == 2);
            if !routes_ready {
                return false;
            }
            if let Ok(resolved) = a.resolve_name("worker-alias") {
                let internal = internal_delivery_route(resolved.node_id, resolved.incarnation);
                if a.best_routes
                    .get(&internal)
                    .is_some_and(|b| b.origin == 3 && b.next_hop == Some(2))
                {
                    resolved_c = Some(resolved);
                    return true;
                }
            }
            false
        });
        let resolved_c = resolved_c.unwrap();
        assert_eq!(resolved_c.node_id, 3);

        // 1. Ordinary anycast call from A to `"work.echo"` must still hit nearest provider B!
        let (tx_any, rx_any) = mpsc::channel();
        node_a.handle_cmd(NodeCmd::CallSync {
            route: "work.echo".to_owned(),
            payload: Value::Str("anycast-ping".to_owned()),
            tx: tx_any,
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut evs = Vec::new();
        while Instant::now() < deadline {
            let b_events = node_b.next_events_filtered(0, 8, true);
            for ev in b_events {
                if ev.get_str("kind") == Some("request") {
                    assert_eq!(ev.get_str("route"), Some("work.echo"));
                    let in_id = ev.get_i64("in_id").unwrap();
                    let (tx_r, rx_r) = mpsc::channel();
                    assert!(node_b.send_cmd(NodeCmd::Reply {
                        in_id,
                        payload: Value::Str("from-b".to_owned()),
                        tx: tx_r,
                    }));
                    rx_r.recv().unwrap().unwrap();
                }
            }
            if let Ok(reply) = rx_any.try_recv() {
                assert_eq!(reply, Ok(Value::Str("from-b".to_owned())));
                break;
            }
            pump_node_once(&mut node_a, &mut evs, 5);
        }
        let b_stats_before = query_stats_live(&node_b);
        assert_eq!(b_stats_before.get_i64("local_served"), Some(1));
        assert_eq!(b_stats_before.get_i64("transit_forwarded"), Some(0));

        // 2. Named single-reply delivery from A targeting C's `(node_id, incarnation)` for `"work.echo"`:
        //    B must transit-splice WITHOUT decoding or intercepting, and C must serve `"work.echo"` once!
        let (tx_named, rx_named) = mpsc::channel();
        let orig_payload = Value::Map(vec![
            ("job".to_owned(), Value::Int(42)),
            ("note".to_owned(), Value::Str("for-c-only".to_owned())),
        ]);
        node_a.deliver_named_call(
            OutboundReplySink::Sync { tx: tx_named },
            resolved_c.node_id,
            resolved_c.incarnation,
            "work.echo".to_owned(),
            orig_payload.clone(),
        );
        let mut got_named_reply = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            assert!(
                node_b.next_events_filtered(0, 8, true).is_empty(),
                "transit node B must never intercept named call to C"
            );
            for ev in node_c.next_events_filtered(0, 8, true) {
                if ev.get_str("kind") == Some("request") {
                    assert_eq!(ev.get_str("route"), Some("work.echo"));
                    assert_eq!(ev.get("payload"), Some(&orig_payload));
                    assert_eq!(ev.get_i64("hops"), Some(2));
                    assert_eq!(ev.get_bool("single_reply"), Some(true));
                    let in_id = ev.get_i64("in_id").unwrap();
                    let (tx_r, rx_r) = mpsc::channel();
                    assert!(node_c.send_cmd(NodeCmd::Reply {
                        in_id,
                        payload: Value::Str("from-c".to_owned()),
                        tx: tx_r,
                    }));
                    rx_r.recv().unwrap().unwrap();
                }
            }
            if let Ok(reply) = rx_named.try_recv() {
                got_named_reply = Some(reply);
                break;
            }
            pump_node_once(&mut node_a, &mut evs, 5);
        }
        assert_eq!(got_named_reply, Some(Ok(Value::Str("from-c".to_owned()))));

        let b_stats_after = query_stats_live(&node_b);
        let c_stats_after = query_stats_live(&node_c);
        assert_eq!(
            b_stats_after.get_i64("local_served"),
            Some(1),
            "B local_served must remain 1"
        );
        assert!(
            b_stats_after.get_i64("transit_forwarded").unwrap_or(0) >= 2,
            "B must have transit-forwarded Open and Reply frames"
        );
        assert_eq!(c_stats_after.get_i64("local_served"), Some(1));

        // 3. Bidirectional named stream A -> B -> C (`open_named_stream`).
        let stream_id = node_a
            .open_named_stream(
                resolved_c.node_id,
                resolved_c.incarnation,
                "work.echo".to_owned(),
                Value::Str("stream-init".to_owned()),
            )
            .unwrap();
        let (tx_s, rx_s) = mpsc::channel();
        node_a.cmd_send(stream_id, Value::Str("chunk-1".to_owned()), &tx_s);
        rx_s.recv().unwrap().unwrap();
        let (tx_f, rx_f) = mpsc::channel();
        node_a.cmd_finish_send(stream_id, &tx_f);
        rx_f.recv().unwrap().unwrap();

        let mut c_in_id = None;
        let mut saw_chunk = false;
        let mut saw_in_done = false;
        let mut saw_item = false;
        let mut saw_done = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !(saw_item && saw_done) {
            assert_eq!(node_b.next_events_filtered(0, 8, true), Vec::<Value>::new());
            for ev in node_c.next_events_filtered(0, 8, true) {
                match ev.get_str("kind") {
                    Some("request") => {
                        assert_eq!(ev.get_str("route"), Some("work.echo"));
                        assert_eq!(
                            ev.get("payload"),
                            Some(&Value::Str("stream-init".to_owned()))
                        );
                        assert_eq!(ev.get_bool("single_reply"), Some(false));
                        c_in_id = ev.get_i64("in_id");
                    }
                    Some("inbound_send") => {
                        assert_eq!(ev.get("payload"), Some(&Value::Str("chunk-1".to_owned())));
                        saw_chunk = true;
                    }
                    Some("inbound_done") => {
                        saw_in_done = true;
                        if let Some(in_id) = c_in_id {
                            let (tx_p, rx_p) = mpsc::channel();
                            assert!(node_c.send_cmd(NodeCmd::PushItem {
                                in_id,
                                payload: Value::Str("stream-reply".to_owned()),
                                tx: tx_p,
                            }));
                            assert!(rx_p.recv().unwrap().unwrap());
                            let (tx_fin, rx_fin) = mpsc::channel();
                            assert!(node_c.send_cmd(NodeCmd::Finish { in_id, tx: tx_fin }));
                            rx_fin.recv().unwrap().unwrap();
                        }
                    }
                    _ => {}
                }
            }
            pump_node_once(&mut node_a, &mut evs, 5);
            for ev in drain_events_from_state(&node_a) {
                match ev.get_str("kind") {
                    Some("item") => {
                        assert_eq!(ev.get_i64("stream_id"), Some(stream_id));
                        assert_eq!(ev.get("data"), Some(&Value::Str("stream-reply".to_owned())));
                        saw_item = true;
                    }
                    Some("done") => {
                        assert_eq!(ev.get_i64("stream_id"), Some(stream_id));
                        saw_done = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_chunk && saw_in_done && saw_item && saw_done);

        // User-facing routes() / stats() on A/B/C never expose synthetic internal routes.
        assert!(
            find_route_entry(
                &query_routes(&node_b),
                &internal_delivery_route(resolved_c.node_id, resolved_c.incarnation)
            )
            .is_none()
        );

        // Disable naming on C and verify named delivery fails cleanly once withdrawn.
        assert!(cmd_disable_names(&node_c));
        pump_until(&mut node_a, Duration::from_secs(5), |a| {
            !a.best_routes.contains_key(&internal_delivery_route(
                resolved_c.node_id,
                resolved_c.incarnation,
            ))
        });
        let (tx_after, rx_after) = mpsc::channel();
        node_a.deliver_named_call(
            OutboundReplySink::Sync { tx: tx_after },
            resolved_c.node_id,
            resolved_c.incarnation,
            "work.echo".to_owned(),
            Value::Nil,
        );
        assert_eq!(rx_after.recv().unwrap(), Err("no_route".to_owned()));

        node_a.cleanup_listener();
        crate::mesh::reset_handles();
    }

    #[test]
    fn portable_relay_transits_internal_lsa_and_named_open_untouched() {
        let (_dir_a, mut node_a) = test_node(1);
        let (_dir_c, mut node_c) = test_node(3);
        node_c
            .local_routes
            .insert("work.echo".to_owned(), fnv1a_64("work.echo"));
        node_c.local_routes_sorted.push("work.echo".to_owned());

        let keyring = MeshKeyring::new("portable-relay", 1, &[1, 3]);
        let wall0 = 1_700_000_000_000;
        let t0 = Instant::now();
        node_a
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();
        node_c
            .configure_names_at(keyring.config_for(3), wall0)
            .unwrap();

        let mut peer_a = attach_peer_link(&mut node_a, 2);
        let mut peer_c = attach_peer_link(&mut node_c, 2);
        let mut dec_a = FrameDecoder::default();
        let mut dec_c = FrameDecoder::default();

        // Portable Relay (node 2) connected to native A (slot 1) and native C (slot 3).
        let mut relay = Relay::new(2, 100);
        let cid_a = ConnectionId {
            slot: 1,
            generation: 1,
        };
        let cid_c = ConnectionId {
            slot: 3,
            generation: 1,
        };
        relay.connect(cid_a, None).unwrap();
        relay.connect(cid_c, None).unwrap();

        let hello_for = |origin: u16| RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(&Value::Map(vec![
                ("kind".to_owned(), Value::Str("mesh".to_owned())),
                ("lsa_endpoints".to_owned(), Value::Int(1)),
                ("lsa_names".to_owned(), Value::Int(1)),
                ("node_id".to_owned(), Value::Int(i64::from(origin))),
            ])),
        };
        let mut first_hello = Vec::new();
        encode_raw_frame(&hello_for(1), &mut first_hello).unwrap();
        relay.input(cid_a, &first_hello).unwrap();
        let mut third_hello = Vec::new();
        encode_raw_frame(&hello_for(3), &mut third_hello).unwrap();
        relay.input(cid_c, &third_hello).unwrap();

        // Originate A and C LSAs (C carries @faber/mesh-node-3:i<inc_C>) and pump frames through Relay.
        node_a.originate_my_lsa_at(None, t0, wall0);
        node_c.originate_my_lsa_at(None, t0, wall0);

        let pump_pair = |node_a: &mut NodeState,
                         peer_a: &mut UnixStream,
                         dec_a: &mut FrameDecoder,
                         node_c: &mut NodeState,
                         peer_c: &mut UnixStream,
                         dec_c: &mut FrameDecoder,
                         relay: &mut Relay| {
            let mut evs = Vec::new();
            for _ in 0..8 {
                pump_node_once(node_a, &mut evs, 1);
                pump_node_once(node_c, &mut evs, 1);
                for f in read_frames_nonblocking(peer_a, dec_a) {
                    let mut raw = Vec::new();
                    encode_raw_frame(&f, &mut raw).unwrap();
                    relay.input(cid_a, &raw).unwrap();
                }
                for f in read_frames_nonblocking(peer_c, dec_c) {
                    let mut raw = Vec::new();
                    encode_raw_frame(&f, &mut raw).unwrap();
                    relay.input(cid_c, &raw).unwrap();
                }
                for action in relay.take_actions() {
                    if let Action::Send { connection, bytes } = action {
                        if connection == cid_a {
                            peer_a.write_all(&bytes).unwrap();
                        } else if connection == cid_c {
                            peer_c.write_all(&bytes).unwrap();
                        }
                    }
                }
            }
        };

        pump_pair(
            &mut node_a,
            &mut peer_a,
            &mut dec_a,
            &mut node_c,
            &mut peer_c,
            &mut dec_c,
            &mut relay,
        );

        let c_internal = internal_delivery_route(3, node_c.my_incarnation);
        assert_eq!(
            node_a
                .best_routes
                .get(&c_internal)
                .map(|b| (b.origin, b.next_hop)),
            Some((3, Some(2)))
        );

        // Send named call from A -> Relay B -> C and reply C -> Relay B -> A.
        let (tx, rx) = mpsc::channel();
        node_a.deliver_named_call(
            OutboundReplySink::Sync { tx },
            3,
            node_c.my_incarnation,
            "work.echo".to_owned(),
            Value::Str("via-portable-relay".to_owned()),
        );
        pump_pair(
            &mut node_a,
            &mut peer_a,
            &mut dec_a,
            &mut node_c,
            &mut peer_c,
            &mut dec_c,
            &mut relay,
        );

        let c_events = drain_events_from_state(&node_c);
        let req = c_events
            .iter()
            .find(|ev| ev.get_str("kind") == Some("request"))
            .expect("node C must receive unwrapped request via portable Relay");
        assert_eq!(req.get_str("route"), Some("work.echo"));
        assert_eq!(
            req.get("payload"),
            Some(&Value::Str("via-portable-relay".to_owned()))
        );
        let in_id = req.get_i64("in_id").unwrap();
        let (tx_r, rx_r) = mpsc::channel();
        node_c.handle_cmd(NodeCmd::Reply {
            in_id,
            payload: Value::Str("relay-ack".to_owned()),
            tx: tx_r,
        });
        rx_r.recv().unwrap().unwrap();

        pump_pair(
            &mut node_a,
            &mut peer_a,
            &mut dec_a,
            &mut node_c,
            &mut peer_c,
            &mut dec_c,
            &mut relay,
        );
        assert_eq!(rx.recv().unwrap(), Ok(Value::Str("relay-ack".to_owned())));
        assert_eq!(relay.active_splices(), 0);

        node_a.cleanup_listener();
        node_c.cleanup_listener();
    }

    #[test]
    fn loopback_named_delivery_validates_strictly_and_never_forwards_elsewhere() {
        let (_dir, mut state) = test_node(1);
        let _peer2 = attach_peer_link(&mut state, 2);
        let wall0 = 1_700_000_000_000;
        state.originate_my_lsa_at(None, Instant::now(), wall0);

        // Remote peer 2 offers `"remote.only"` so `best_routes` contains it!
        let lsa2 = make_lsa_bytes(2, 1, 1, &[1], &["remote.only"]);
        state.handle_lsa_at(2, &lsa2, wall0);
        state.recompute_ls_routes_at(wall0);
        assert!(state.best_routes.contains_key("remote.only"));

        // 1. Naming disabled -> rejected immediately.
        let (tx, rx) = mpsc::channel();
        state.deliver_named_call(
            OutboundReplySink::Sync { tx },
            1,
            state.my_incarnation,
            "local.op".to_owned(),
            Value::Nil,
        );
        assert_eq!(rx.recv().unwrap(), Err("naming_disabled".to_owned()));
        assert_eq!(
            state.open_named_stream(1, state.my_incarnation, "local.op".to_owned(), Value::Nil),
            Err("naming_disabled".to_owned())
        );

        let keyring = MeshKeyring::new("loopback", 1, &[1, 2]);
        state
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();
        state
            .local_routes
            .insert("local.op".to_owned(), fnv1a_64("local.op"));
        state.local_routes_sorted.push("local.op".to_owned());

        // 2. Stale incarnation -> rejected.
        let (tx, rx) = mpsc::channel();
        state.deliver_named_call(
            OutboundReplySink::Sync { tx },
            1,
            state.my_incarnation + 1,
            "local.op".to_owned(),
            Value::Nil,
        );
        assert_eq!(rx.recv().unwrap(), Err("stale_incarnation".to_owned()));

        // 3. Missing local operation (even though peer 2 offers `"remote.only"`) -> NEVER forwarded!
        let (tx, rx) = mpsc::channel();
        state.deliver_named_call(
            OutboundReplySink::Sync { tx },
            1,
            state.my_incarnation,
            "remote.only".to_owned(),
            Value::Str("stay-local".to_owned()),
        );
        assert_eq!(
            rx.recv().unwrap(),
            Err("missing_local_operation".to_owned())
        );
        assert_eq!(
            state.open_named_stream(
                1,
                state.my_incarnation,
                "remote.only".to_owned(),
                Value::Nil
            ),
            Err("missing_local_operation".to_owned())
        );
        assert!(state.outbound_calls.is_empty());
        assert!(state.outbound_streams.is_empty());

        // 4. Nested wrapper / reserved inner operation -> rejected.
        let (tx, rx) = mpsc::channel();
        state.deliver_named_call(
            OutboundReplySink::Sync { tx },
            1,
            state.my_incarnation,
            internal_delivery_route(1, state.my_incarnation),
            Value::Nil,
        );
        assert_eq!(rx.recv().unwrap(), Err("nested_named_open".to_owned()));

        let nested = wrap_named_open(1, state.my_incarnation, "local.op", Value::Int(1)).unwrap();
        let (tx, rx) = mpsc::channel();
        state.deliver_named_call(
            OutboundReplySink::Sync { tx },
            1,
            state.my_incarnation,
            "local.op".to_owned(),
            nested,
        );
        assert_eq!(rx.recv().unwrap(), Err("nested_named_open".to_owned()));

        // 5. Valid loopback call and loopback stream deliver original route & payload.
        let (tx, rx) = mpsc::channel();
        state.deliver_named_call(
            OutboundReplySink::Sync { tx },
            1,
            state.my_incarnation,
            "local.op".to_owned(),
            Value::Str("loopback-ok".to_owned()),
        );
        let events = drain_events_from_state(&state);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].get_str("route"), Some("local.op"));
        assert_eq!(
            events[0].get("payload"),
            Some(&Value::Str("loopback-ok".to_owned()))
        );
        let in_id = events[0].get_i64("in_id").unwrap();
        let (tx_r, rx_r) = mpsc::channel();
        state.handle_cmd(NodeCmd::Reply {
            in_id,
            payload: Value::Int(99),
            tx: tx_r,
        });
        rx_r.recv().unwrap().unwrap();
        assert_eq!(rx.recv().unwrap(), Ok(Value::Int(99)));

        let stream_id = state
            .open_named_stream(
                1,
                state.my_incarnation,
                "local.op".to_owned(),
                Value::Str("loop-stream".to_owned()),
            )
            .unwrap();
        let (tx_send, rx_send) = mpsc::channel();
        state.cmd_send(stream_id, Value::Int(7), &tx_send);
        rx_send.recv().unwrap().unwrap();
        let evs = drain_events_from_state(&state);
        assert_eq!(evs[0].get_str("route"), Some("local.op"));
        assert_eq!(evs[0].get_bool("single_reply"), Some(false));
        assert_eq!(evs[1].get_str("kind"), Some("inbound_send"));
        assert_eq!(evs[1].get("payload"), Some(&Value::Int(7)));

        state.cleanup_listener();
    }

    #[test]
    fn destination_rejects_stale_disabled_missing_malformed_nested_and_inbound_limits() {
        let (_dir, mut state) = test_node(2);
        let mut peer1 = RawPeerSession::new(attach_peer_link(&mut state, 1));
        let _peer3 = attach_peer_link(&mut state, 3);
        let wall0 = 1_700_000_000_000;

        // Peer 3 offers `"elsewhere.op"`, while node 2 only offers `"local.only"`.
        let lsa3 = make_lsa_bytes(3, 1, 1, &[2], &["elsewhere.op"]);
        state.handle_lsa_at(3, &lsa3, wall0);
        state
            .local_routes
            .insert("local.only".to_owned(), fnv1a_64("local.only"));
        state.local_routes_sorted.push("local.only".to_owned());
        state.recompute_ls_routes_at(wall0);

        let my_inc = state.my_incarnation;
        let valid_route = internal_delivery_route(2, my_inc);
        let valid_payload =
            encode_value_vec(&wrap_named_open(2, my_inc, "local.only", Value::Int(1)).unwrap());

        // 1. Naming disabled on destination -> rejected, never forwarded.
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                valid_payload.clone(),
            ),
            "naming_disabled"
        );

        // Enable naming on destination node 2.
        let keyring = MeshKeyring::new("dest-neg", 1, &[1, 2, 3]);
        state
            .configure_names_at(keyring.config_for(2), wall0)
            .unwrap();

        // 2. Malformed reserved route -> rejected, never forwarded.
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                "@faber/mesh-node-02:i1".to_owned(),
                FLAG_END_STREAM,
                valid_payload.clone(),
            ),
            "malformed_named_open"
        );

        // 3. Stale incarnation in outer route -> rejected, never forwarded.
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                internal_delivery_route(2, my_inc + 99),
                FLAG_END_STREAM,
                valid_payload,
            ),
            "stale_incarnation"
        );

        // 4. Missing local operation (even when peer 3 offers `"elsewhere.op"`) -> rejected, NEVER forwarded!
        let missing_op_payload =
            encode_value_vec(&wrap_named_open(2, my_inc, "elsewhere.op", Value::Nil).unwrap());
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                missing_op_payload,
            ),
            "missing_local_operation"
        );
        assert_eq!(state.stats.transit_forwarded, 0);

        // 5. Corrupt outer payload bytes -> malformed_named_open.
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                vec![0xff, 0x00],
            ),
            "malformed_named_open"
        );

        // 6. Wrong inner node_id or stale inner incarnation inside envelope -> rejected.
        let wrong_id = encode_value_vec(&Value::Map(vec![
            (
                "kind".to_owned(),
                Value::Str(NAMED_OPEN_ENVELOPE_KIND.to_owned()),
            ),
            ("v".to_owned(), Value::Int(1)),
            ("node_id".to_owned(), Value::Int(9)),
            (
                "incarnation".to_owned(),
                Value::Bytes(my_inc.to_be_bytes().to_vec()),
            ),
            ("route".to_owned(), Value::Str("local.only".to_owned())),
            ("payload".to_owned(), Value::Nil),
        ]));
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                wrong_id,
            ),
            "wrong_node_id"
        );

        let wrong_inner_inc = encode_value_vec(&Value::Map(vec![
            (
                "kind".to_owned(),
                Value::Str(NAMED_OPEN_ENVELOPE_KIND.to_owned()),
            ),
            ("v".to_owned(), Value::Int(1)),
            ("node_id".to_owned(), Value::Int(2)),
            (
                "incarnation".to_owned(),
                Value::Bytes((my_inc + 1).to_be_bytes().to_vec()),
            ),
            ("route".to_owned(), Value::Str("local.only".to_owned())),
            ("payload".to_owned(), Value::Nil),
        ]));
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                wrong_inner_inc,
            ),
            "stale_incarnation"
        );

        // 7. Nested inner reserved route OR nested inner wrapper payload -> nested_named_open.
        let nested_route = encode_value_vec(&Value::Map(vec![
            (
                "kind".to_owned(),
                Value::Str(NAMED_OPEN_ENVELOPE_KIND.to_owned()),
            ),
            ("v".to_owned(), Value::Int(1)),
            ("node_id".to_owned(), Value::Int(2)),
            (
                "incarnation".to_owned(),
                Value::Bytes(my_inc.to_be_bytes().to_vec()),
            ),
            (
                "route".to_owned(),
                Value::Str(internal_delivery_route(3, 1)),
            ),
            ("payload".to_owned(), Value::Nil),
        ]));
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                nested_route,
            ),
            "nested_named_open"
        );

        let inner_wrap = wrap_named_open(2, my_inc, "local.only", Value::Int(5)).unwrap();
        let nested_payload = encode_value_vec(&Value::Map(vec![
            (
                "kind".to_owned(),
                Value::Str(NAMED_OPEN_ENVELOPE_KIND.to_owned()),
            ),
            ("v".to_owned(), Value::Int(1)),
            ("node_id".to_owned(), Value::Int(2)),
            (
                "incarnation".to_owned(),
                Value::Bytes(my_inc.to_be_bytes().to_vec()),
            ),
            ("route".to_owned(), Value::Str("local.only".to_owned())),
            ("payload".to_owned(), inner_wrap),
        ]));
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                nested_payload,
            ),
            "nested_named_open"
        );

        // 8. Inbound limits enforcement on hosted nodes (stream flags, oversized payload, count limits).
        state.inbound_limits = Some(InboundLimits {
            per_connection: 1,
            global: 1,
            payload_bytes: 256,
        });
        let small_valid =
            encode_value_vec(&wrap_named_open(2, my_inc, "local.only", Value::Int(1)).unwrap());
        assert!(small_valid.len() <= 256);

        // Streaming (FLAG_END_STREAM == 0) refused.
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                0,
                small_valid.clone(),
            ),
            "hosted_payload_or_stream_refused"
        );

        // Oversized wrapped payload (> 256 bytes) refused.
        let big_valid = encode_value_vec(
            &wrap_named_open(2, my_inc, "local.only", Value::Str("x".repeat(300))).unwrap(),
        );
        assert!(big_valid.len() > 256);
        assert_eq!(
            peer1.send_open_and_expect_error(
                &mut state,
                valid_route.clone(),
                FLAG_END_STREAM,
                big_valid,
            ),
            "hosted_payload_or_stream_refused"
        );

        // First valid wrapped open succeeds (consumes 1/1 inbound slot); second hits hosted_inbound_limit!
        let conv_ok = peer1.next_conv;
        peer1.next_conv += 2;
        send_wire_frame(
            &mut peer1.stream,
            &RawFrame {
                kind: FrameKind::Open,
                flags: FLAG_END_STREAM,
                ttl: CALL_TTL,
                hops: 1,
                conv_id: conv_ok,
                seq: 0,
                deadline_ms: 0,
                route: valid_route.clone(),
                payload: small_valid.clone(),
            },
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut accepted = false;
        while Instant::now() < deadline {
            pump_node_once(&mut state, &mut peer1.evs, 5);
            let ev_list = drain_events_from_state(&state);
            if ev_list
                .iter()
                .any(|ev| ev.get_str("kind") == Some("request"))
            {
                accepted = true;
                break;
            }
        }
        assert!(accepted, "first bounded wrapped request must be accepted");

        assert_eq!(
            peer1
                .send_open_and_expect_error(&mut state, valid_route, FLAG_END_STREAM, small_valid,),
            "hosted_inbound_limit"
        );

        state.cleanup_listener();
    }
}
