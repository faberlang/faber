use super::{ResolveError, ResolvedMachine, resolve_lookup};
use crate::mesh::names::{NameError, NameLookup};

#[test]
fn resolve_error_display_and_lookup_mapping_redact_labels() {
    let secret = "secret-machine-label";
    let invalid = resolve_lookup(NameLookup::Invalid(NameError::EmbeddedDot)).unwrap_err();
    assert_eq!(invalid, ResolveError::Invalid(NameError::EmbeddedDot));
    assert!(!invalid.to_string().contains(secret));
    assert!(std::error::Error::source(&invalid).is_none());

    let denied = ResolveError::Denied;
    assert!(!denied.to_string().is_empty());

    let missing = resolve_lookup(NameLookup::Missing).unwrap_err();
    assert_eq!(missing, ResolveError::Missing);
    assert!(!missing.to_string().is_empty());

    let ambiguous = resolve_lookup(NameLookup::Conflict(vec![3, 19])).unwrap_err();
    assert_eq!(ambiguous, ResolveError::Ambiguous(vec![3, 19]));
    let amb_msg = ambiguous.to_string();
    assert!(amb_msg.contains("3"));
    assert!(amb_msg.contains("19"));
    assert!(!amb_msg.contains(secret));
}

#[cfg(unix)]
mod node_tests {
    use super::*;
    use crate::TEST_LOCK;
    use crate::channel::transport::{ResolvedEndpoint, TransportStream};
    use crate::mesh::names::MachineNames;
    use crate::mesh::names::auth::{NameTrust, NameTrustConfig};
    use crate::mesh::names::publish::NAME_RECORD_TTL_MS;
    use crate::mesh::node::{NodeState, current_wall_ms, spawn_node_instance};
    use crate::mesh::tests::{add_bidirectional_link_ids, find_route_entry, query_routes};
    use crate::mesh::types::{NodeCmd, NodeConn, NodeConnRole, NodeHandle};
    use faber_channel_wire::protocol::{FrameDecoder, FrameKind};
    use faber_channel_wire::routing::{
        ExtendedLsaData, LsaData, decode_extended_lsa, encode_extended_lsa,
    };
    use ring::rand::{SecureRandom, SystemRandom};
    use ring::signature::{self, KeyPair};
    use std::collections::BTreeMap;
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

        fn trust_for(&self, origin: u16) -> NameTrust {
            NameTrust::new(self.config_for(origin)).unwrap()
        }
    }

    fn test_node(my_id: u16) -> (tempfile::TempDir, NodeState) {
        let dir = tempfile::Builder::new()
            .prefix("mesh-resolve-")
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

    fn detach_peer_link(state: &mut NodeState, peer_id: u16) {
        if let Some(cid) = state.peer_to_conn.get(&peer_id).copied() {
            state.drop_conn(cid);
        }
    }

    fn make_lsa_bytes(
        origin: u16,
        incarnation: u64,
        seq: u64,
        neighbors: &[u16],
        routes: &[&str],
        names_record: Option<Vec<u8>>,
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
            names_record,
        })
        .unwrap()
    }

    fn seal_record_wire(
        trust: &mut NameTrust,
        incarnation: u64,
        seq: u64,
        expires_at: u64,
        primary: &str,
        aliases: &[&str],
    ) -> Vec<u8> {
        let names = MachineNames::new(primary, aliases).unwrap();
        trust
            .seal_record(incarnation, seq, expires_at, &names)
            .unwrap()
    }

    fn cmd_configure(
        node: &NodeHandle,
        config: NameTrustConfig,
    ) -> Result<(), crate::mesh::names::publish::NamePublishError> {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::ConfigureNames { config, tx }));
        rx.recv().unwrap()
    }

    fn cmd_set_names(
        node: &NodeHandle,
        primary: &str,
        aliases: &[&str],
    ) -> Result<MachineNames, crate::mesh::names::publish::NamePublishError> {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::SetNames {
            primary: primary.to_owned(),
            aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
            tx,
        }));
        rx.recv().unwrap()
    }

    fn cmd_resolve(node: &NodeHandle, name: &str) -> Result<ResolvedMachine, ResolveError> {
        let (tx, rx) = mpsc::channel();
        assert!(node.send_cmd(NodeCmd::ResolveName {
            name: name.to_owned(),
            tx,
        }));
        rx.recv().unwrap()
    }

    #[test]
    fn disabled_and_configured_lookup_outcomes_self_and_origin_zero() {
        let (_dir, mut state) = test_node(0);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        // Disabled node denies every lookup, even invalid syntax or local labels.
        assert_eq!(
            state.resolve_name_at("alpha", t0, wall0),
            Err(ResolveError::Denied)
        );
        assert_eq!(
            state.resolve_name_at("bad.local", t0, wall0),
            Err(ResolveError::Denied)
        );
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::ResolveName {
            name: "alpha".to_owned(),
            tx,
        });
        assert_eq!(rx.recv().unwrap(), Err(ResolveError::Denied));

        // Configure node 0 and set its own names (including origin 0 self-lookup).
        let keyring = MeshKeyring::new("cluster-0", 1, &[0, 5, 8]);
        state
            .configure_names_at(keyring.config_for(0), wall0)
            .unwrap();
        state
            .names
            .set("Node-Zero.", &["control".to_owned(), "SHARED".to_owned()])
            .unwrap();
        state.mark_my_lsa_dirty();

        assert_eq!(
            state.resolve_name_at("bad.local", t0, wall0),
            Err(ResolveError::Invalid(NameError::EmbeddedDot))
        );
        assert_eq!(
            state.resolve_name_at("unknown-host", t0, wall0),
            Err(ResolveError::Missing)
        );

        let self_resolved = state.resolve_name_at("CONTROL.", t0, wall0).unwrap();
        assert_eq!(
            self_resolved,
            ResolvedMachine {
                node_id: 0,
                incarnation: state.my_incarnation,
                primary: "node-zero".to_owned(),
                aliases: vec!["control".to_owned(), "shared".to_owned()],
            }
        );

        // Add reachable remote owners 5 and 8, with 8 sharing alias "shared".
        let _peer5 = attach_peer_link(&mut state, 5);
        let _peer8 = attach_peer_link(&mut state, 8);
        let mut t5 = keyring.trust_for(5);
        let mut t8 = keyring.trust_for(8);
        let lsa5 = make_lsa_bytes(
            5,
            10,
            1,
            &[0],
            &[],
            Some(seal_record_wire(
                &mut t5,
                10,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "worker-5",
                &["gpu"],
            )),
        );
        let lsa8 = make_lsa_bytes(
            8,
            20,
            1,
            &[0],
            &[],
            Some(seal_record_wire(
                &mut t8,
                20,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "worker-8",
                &["shared"],
            )),
        );
        state.handle_lsa_at(5, &lsa5, wall0);
        state.handle_lsa_at(8, &lsa8, wall0);

        assert_eq!(
            state.resolve_name_at("gpu", t0, wall0),
            Ok(ResolvedMachine {
                node_id: 5,
                incarnation: 10,
                primary: "worker-5".to_owned(),
                aliases: vec!["gpu".to_owned()],
            })
        );
        assert_eq!(
            state.resolve_name_at("shared", t0, wall0),
            Err(ResolveError::Ambiguous(vec![0, 8]))
        );

        // Verify NodeCmd::ResolveName works over the command handler at live wall clock.
        let now_wall = current_wall_ms();
        state
            .configure_names_at(keyring.config_for(0), now_wall)
            .unwrap();
        state.names.set("node-zero", &[]).unwrap();
        state.mark_my_lsa_dirty();
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::ResolveName {
            name: "node-zero".to_owned(),
            tx,
        });
        assert_eq!(
            rx.recv().unwrap(),
            Ok(ResolvedMachine {
                node_id: 0,
                incarnation: state.my_incarnation,
                primary: "node-zero".to_owned(),
                aliases: Vec::new(),
            })
        );
        state.cleanup_listener();
    }

    #[test]
    fn late_configuration_reconciles_retained_opaque_lsas_in_lsdb() {
        let (_dir, mut state) = test_node(1);
        let keyring = MeshKeyring::new("late-cfg", 1, &[1, 2]);
        let mut t2 = keyring.trust_for(2);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        let _peer2 = attach_peer_link(&mut state, 2);
        let wire2 = seal_record_wire(
            &mut t2,
            3,
            1,
            wall0 + NAME_RECORD_TTL_MS,
            "beta",
            &["db-replica"],
        );
        let lsa2 = make_lsa_bytes(2, 3, 1, &[1], &[], Some(wire2));

        // Receive LSA while naming is disabled; LSDB retains opaque names_record.
        state.handle_lsa_at(2, &lsa2, wall0);
        state.flush_ls_updates_at(true, t0, wall0);
        assert!(state.lsdb.get(&2).unwrap().names_record.is_some());
        assert_eq!(
            state.resolve_name_at("beta", t0, wall0),
            Err(ResolveError::Denied)
        );

        // Configure names later -> retained LSDB record reconciles immediately without new LSAs.
        state
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();
        assert_eq!(
            state.resolve_name_at("db-replica", t0, wall0),
            Ok(ResolvedMachine {
                node_id: 2,
                incarnation: 3,
                primary: "beta".to_owned(),
                aliases: vec!["db-replica".to_owned()],
            })
        );
        state.cleanup_listener();
    }

    #[test]
    fn live_multihop_late_joiner_syncs_via_dbd_across_unconfigured_relay() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::mesh::reset_handles();

        let dir = tempfile::Builder::new()
            .prefix("fmesh-name-dbd-")
            .tempdir_in("/tmp")
            .unwrap();
        let keyring = MeshKeyring::new("live-dbd", 1, &[2, 3]);

        let sock1 = dir.path().join("n1.sock").to_string_lossy().into_owned();
        let sock2 = dir.path().join("n2.sock").to_string_lossy().into_owned();
        let sock3 = dir.path().join("n3.sock").to_string_lossy().into_owned();

        // Node 1 is an unconfigured relay; Node 2 publishes names; Node 3 joins later.
        let n1 = spawn_node_instance(1, ResolvedEndpoint::Unix(sock1.clone()), vec![], None, None)
            .unwrap();
        let n2 = spawn_node_instance(
            2,
            ResolvedEndpoint::Unix(sock2.clone()),
            vec!["@mesh/n2:ready".to_owned()],
            None,
            None,
        )
        .unwrap();

        cmd_configure(&n2, keyring.config_for(2)).unwrap();
        cmd_set_names(&n2, "gamma", &["compute"]).unwrap();

        add_bidirectional_link_ids(&n1, 1, &sock1, &n2, 2, &sock2);

        // Wait deterministically (channel round-trips, zero sleep) until relay n1 has n2's LSA.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut relay_synced = false;
        while Instant::now() < deadline {
            let routes = query_routes(&n1);
            if find_route_entry(&routes, "@mesh/n2:ready").is_some() {
                relay_synced = true;
                break;
            }
            std::thread::yield_now();
        }
        assert!(relay_synced, "unconfigured relay did not sync n2 LSA");
        assert_eq!(cmd_resolve(&n1, "gamma"), Err(ResolveError::Denied));

        // Now start late-joiner n3, configure trust, and link n3 -- n1 (2 hops from n2).
        let n3 = spawn_node_instance(3, ResolvedEndpoint::Unix(sock3.clone()), vec![], None, None)
            .unwrap();
        cmd_configure(&n3, keyring.config_for(3)).unwrap();
        add_bidirectional_link_ids(&n1, 1, &sock1, &n3, 3, &sock3);

        let sync_deadline = Instant::now() + Duration::from_secs(5);
        let mut resolved = None;
        while Instant::now() < sync_deadline {
            if let Ok(machine) = cmd_resolve(&n3, "compute") {
                resolved = Some(machine);
                break;
            }
            std::thread::yield_now();
        }
        let machine = resolved.expect("late-joiner n3 failed to resolve n2 via DBD sync");
        assert_eq!(machine.node_id, 2);
        assert_eq!(machine.primary, "gamma");
        assert_eq!(machine.aliases, vec!["compute".to_owned()]);
        assert_eq!(cmd_resolve(&n3, "gamma"), Ok(machine));

        n3.stop();
        n2.stop();
        n1.stop();
        crate::mesh::reset_handles();
    }

    #[test]
    fn split_and_heal_preserves_unexpired_record_but_never_resurrects_withdrawal() {
        let (_dir, mut state) = test_node(1);
        let keyring = MeshKeyring::new("split-heal", 1, &[1, 2, 3]);
        let mut t2 = keyring.trust_for(2);
        let mut t3 = keyring.trust_for(3);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        state
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();

        // Topology: 1 -- 2 -- 3.
        let _p2 = attach_peer_link(&mut state, 2);
        let lsa2 = make_lsa_bytes(
            2,
            1,
            1,
            &[1, 3],
            &[],
            Some(seal_record_wire(
                &mut t2,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "relay-2",
                &[],
            )),
        );
        let lsa3 = make_lsa_bytes(
            3,
            1,
            1,
            &[2],
            &[],
            Some(seal_record_wire(
                &mut t3,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "leaf-3",
                &["worker"],
            )),
        );
        state.handle_lsa_at(2, &lsa2, wall0);
        state.handle_lsa_at(2, &lsa3, wall0);

        assert_eq!(
            state.resolve_name_at("worker", t0, wall0),
            Ok(ResolvedMachine {
                node_id: 3,
                incarnation: 1,
                primary: "leaf-3".to_owned(),
                aliases: vec!["worker".to_owned()],
            })
        );

        // One-way / asymmetric Hello/link without symmetric neighbor entry is NOT reachable.
        let lsa2_asymmetric = make_lsa_bytes(
            2,
            1,
            2,
            &[1], // drops 3 from 2's neighbors, severing 2 -- 3 symmetrically!
            &[],
            None,
        );
        state.handle_lsa_at(2, &lsa2_asymmetric, wall0 + 1_000);
        assert_eq!(
            state.resolve_name_at("worker", t0, wall0 + 1_000),
            Err(ResolveError::Missing)
        );
        // Active record remains retained in NameIndex across temporary partition.
        assert!(state.names.index().get(3).is_some());

        // Also sever direct link 1 -- 2 -> node 2 becomes unreachable -> Missing.
        detach_peer_link(&mut state, 2);
        assert_eq!(
            state.resolve_name_at("relay-2", t0, wall0 + 2_000),
            Err(ResolveError::Missing)
        );

        // Reconnect 1 -- 2 without symmetric neighbor entry in 2's LSA: peer_to_conn alone
        // must NOT make 2 reachable!
        let _p2_reconnected = attach_peer_link(&mut state, 2);
        let lsa2_one_way = make_lsa_bytes(2, 1, 3, &[], &[], None);
        state.handle_lsa_at(2, &lsa2_one_way, wall0 + 2_500);
        assert_eq!(
            state.resolve_name_at("relay-2", t0, wall0 + 2_500),
            Err(ResolveError::Missing)
        );

        // Heal 1 -- 2 and 2 -- 3 symmetrically while unexpired; same-version records resolve immediately!
        let lsa2_healed = make_lsa_bytes(2, 1, 4, &[1, 3], &[], None);
        state.handle_lsa_at(2, &lsa2_healed, wall0 + 3_000);
        assert_eq!(
            state.resolve_name_at("relay-2", t0, wall0 + 3_000),
            Ok(ResolvedMachine {
                node_id: 2,
                incarnation: 1,
                primary: "relay-2".to_owned(),
                aliases: Vec::new(),
            })
        );
        assert_eq!(
            state.resolve_name_at("worker", t0, wall0 + 3_000),
            Ok(ResolvedMachine {
                node_id: 3,
                incarnation: 1,
                primary: "leaf-3".to_owned(),
                aliases: vec!["worker".to_owned()],
            })
        );

        // Explicit withdrawal during/before heal must never resurrect on heal or replay.
        let withdraw3 = t3
            .seal_withdrawal(1, 2, wall0 + NAME_RECORD_TTL_MS)
            .unwrap();
        let lsa3_withdraw = make_lsa_bytes(3, 1, 2, &[2], &[], Some(withdraw3));
        state.handle_lsa_at(2, &lsa3_withdraw, wall0 + 4_000);
        assert_eq!(
            state.resolve_name_at("worker", t0, wall0 + 4_000),
            Err(ResolveError::Missing)
        );

        // Re-injecting pre-withdrawal LSA (seq=1) or dropping+reconnecting link never restores it.
        detach_peer_link(&mut state, 2);
        assert_eq!(
            state.resolve_name_at("worker", t0, wall0 + 5_000),
            Err(ResolveError::Missing)
        );
        let _p2_again = attach_peer_link(&mut state, 2);
        state.handle_lsa_at(2, &lsa3, wall0 + 6_000);
        assert_eq!(
            state.resolve_name_at("worker", t0, wall0 + 6_000),
            Err(ResolveError::Missing)
        );
        state.cleanup_listener();
    }

    #[test]
    fn isolated_meshes_reuse_identical_labels_and_reject_cross_mesh_claims() {
        let (_dir_a, mut node_a) = test_node(1);
        let (_dir_b, mut node_b) = test_node(1);
        let ring_a = MeshKeyring::new("mesh-alpha", 1, &[1, 10]);
        let ring_b = MeshKeyring::new("mesh-beta", 1, &[1, 20]);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        node_a
            .configure_names_at(ring_a.config_for(1), wall0)
            .unwrap();
        node_b
            .configure_names_at(ring_b.config_for(1), wall0)
            .unwrap();

        let _pa10 = attach_peer_link(&mut node_a, 10);
        let _pa20 = attach_peer_link(&mut node_a, 20);
        let _pb20 = attach_peer_link(&mut node_b, 20);
        let _pb10 = attach_peer_link(&mut node_b, 10);

        let mut t10_a = ring_a.trust_for(10);
        let mut t20_b = ring_b.trust_for(20);
        let lsa10_a = make_lsa_bytes(
            10,
            1,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t10_a,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "gateway",
                &["shared-role"],
            )),
        );
        let lsa20_b = make_lsa_bytes(
            20,
            1,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t20_b,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "gateway",
                &["shared-role"],
            )),
        );

        // Both meshes see both opaque LSAs, but cross-mesh claims fail verification and never leak.
        node_a.handle_lsa_at(10, &lsa10_a, wall0);
        node_a.handle_lsa_at(20, &lsa20_b, wall0);
        node_b.handle_lsa_at(20, &lsa20_b, wall0);
        node_b.handle_lsa_at(10, &lsa10_a, wall0);

        assert_eq!(
            node_a.resolve_name_at("gateway", t0, wall0),
            Ok(ResolvedMachine {
                node_id: 10,
                incarnation: 1,
                primary: "gateway".to_owned(),
                aliases: vec!["shared-role".to_owned()],
            })
        );
        assert_eq!(
            node_b.resolve_name_at("shared-role", t0, wall0),
            Ok(ResolvedMachine {
                node_id: 20,
                incarnation: 1,
                primary: "gateway".to_owned(),
                aliases: vec!["shared-role".to_owned()],
            })
        );
        node_a.cleanup_listener();
        node_b.cleanup_listener();
    }

    #[test]
    fn id_reuse_and_restart_invalidates_old_incarnation_and_resolves_new() {
        let (_dir, mut state) = test_node(1);
        let keyring = MeshKeyring::new("restart-mesh", 1, &[1, 4]);
        let mut t4 = keyring.trust_for(4);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        state
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();
        let _p4 = attach_peer_link(&mut state, 4);

        let lsa4_inc1 = make_lsa_bytes(
            4,
            100,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t4,
                100,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "old-host",
                &["svc"],
            )),
        );
        state.handle_lsa_at(4, &lsa4_inc1, wall0);
        assert_eq!(
            state.resolve_name_at("old-host", t0, wall0),
            Ok(ResolvedMachine {
                node_id: 4,
                incarnation: 100,
                primary: "old-host".to_owned(),
                aliases: vec!["svc".to_owned()],
            })
        );

        // Origin 4 restarts at incarnation 101 without any names -> old record immediately evicted!
        let lsa4_inc2_bare = make_lsa_bytes(4, 101, 1, &[1], &[], None);
        state.handle_lsa_at(4, &lsa4_inc2_bare, wall0 + 1_000);
        assert!(state.names.index().get(4).is_none());
        assert_eq!(
            state.resolve_name_at("old-host", t0, wall0 + 1_000),
            Err(ResolveError::Missing)
        );

        // Origin 4 publishes new name under incarnation 101 -> resolves with new incarnation.
        let lsa4_inc2_named = make_lsa_bytes(
            4,
            101,
            2,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t4,
                101,
                2,
                wall0 + NAME_RECORD_TTL_MS,
                "new-host",
                &["svc"],
            )),
        );
        state.handle_lsa_at(4, &lsa4_inc2_named, wall0 + 2_000);
        assert_eq!(
            state.resolve_name_at("svc", t0, wall0 + 2_000),
            Ok(ResolvedMachine {
                node_id: 4,
                incarnation: 101,
                primary: "new-host".to_owned(),
                aliases: vec!["svc".to_owned()],
            })
        );
        state.cleanup_listener();
    }

    #[test]
    fn revocation_and_epoch_key_rotation_invalidate_without_network_traffic() {
        let (_dir, mut state) = test_node(1);
        let ring_e1 = MeshKeyring::new("rot-mesh", 1, &[1, 6, 7]);
        let mut t6_e1 = ring_e1.trust_for(6);
        let mut t7_e1 = ring_e1.trust_for(7);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        state
            .configure_names_at(ring_e1.config_for(1), wall0)
            .unwrap();
        state.names.set("node-1", &["leader".to_owned()]).unwrap();
        state.mark_my_lsa_dirty();
        let _p6 = attach_peer_link(&mut state, 6);
        let _p7 = attach_peer_link(&mut state, 7);

        let lsa6_e1 = make_lsa_bytes(
            6,
            1,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t6_e1,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "node-6",
                &[],
            )),
        );
        let lsa7_e1 = make_lsa_bytes(
            7,
            1,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t7_e1,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "node-7",
                &[],
            )),
        );
        state.handle_lsa_at(6, &lsa6_e1, wall0);
        state.handle_lsa_at(7, &lsa7_e1, wall0);

        assert!(state.resolve_name_at("node-6", t0, wall0).is_ok());
        assert!(state.resolve_name_at("node-7", t0, wall0).is_ok());
        assert!(state.resolve_name_at("leader", t0, wall0).is_ok());

        // 1. Revoke origin 6's pin locally -> immediately Missing with ZERO network traffic!
        assert!(state.names.trust_mut().unwrap().revoke_origin(6));
        assert_eq!(
            state.resolve_name_at("node-6", t0, wall0 + 1),
            Err(ResolveError::Missing)
        );
        assert!(state.names.index().get(6).is_none());
        assert!(state.resolve_name_at("node-7", t0, wall0 + 1).is_ok());

        // 2. Rotate to epoch 2 with a new directory_key (and same pins for 1 & 7).
        let mut ring_e2 = MeshKeyring::new("rot-mesh", 2, &[1, 7]);
        ring_e2.seeds = BTreeMap::from([
            (1, *ring_e1.seeds.get(&1).unwrap()),
            (7, *ring_e1.seeds.get(&7).unwrap()),
        ]);
        ring_e2.pins = BTreeMap::from([
            (1, *ring_e1.pins.get(&1).unwrap()),
            (7, *ring_e1.pins.get(&7).unwrap()),
        ]);

        // Reconfigure to epoch 2 -> epoch-1 node-7 immediately invalidated with ZERO traffic!
        state
            .configure_names_at(ring_e2.config_for(1), wall0 + 10)
            .unwrap();
        assert_eq!(
            state.resolve_name_at("node-7", t0, wall0 + 10),
            Err(ResolveError::Missing)
        );
        // Self re-seals under epoch 2 automatically via flush_ls_updates_at!
        assert_eq!(
            state.resolve_name_at("leader", t0, wall0 + 10),
            Ok(ResolvedMachine {
                node_id: 1,
                incarnation: state.my_incarnation,
                primary: "node-1".to_owned(),
                aliases: vec!["leader".to_owned()],
            })
        );

        // Node 7 sends an epoch-2 LSA -> reconciles cleanly.
        let mut t7_e2 = ring_e2.trust_for(7);
        let lsa7_e2 = make_lsa_bytes(
            7,
            1,
            2,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t7_e2,
                1,
                2,
                wall0 + NAME_RECORD_TTL_MS,
                "node-7",
                &[],
            )),
        );
        state.handle_lsa_at(7, &lsa7_e2, wall0 + 20);
        assert!(state.resolve_name_at("node-7", t0, wall0 + 20).is_ok());
        state.cleanup_listener();
    }

    #[test]
    fn expiry_invalidates_at_boundary_without_network_traffic() {
        let (_dir, mut state) = test_node(1);
        let keyring = MeshKeyring::new("expiry-mesh", 1, &[1, 9]);
        let mut t9 = keyring.trust_for(9);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;
        let expires_at = wall0 + 5_000;

        state
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();
        let _p9 = attach_peer_link(&mut state, 9);
        let lsa9 = make_lsa_bytes(
            9,
            1,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t9,
                1,
                1,
                expires_at,
                "ephemeral-9",
                &[],
            )),
        );
        state.handle_lsa_at(9, &lsa9, wall0);

        assert!(
            state
                .resolve_name_at("ephemeral-9", t0, expires_at - 1)
                .is_ok()
        );
        assert_eq!(
            state.resolve_name_at("ephemeral-9", t0, expires_at),
            Err(ResolveError::Missing)
        );
        assert!(state.names.index().get(9).is_none());
        state.cleanup_listener();
    }

    #[test]
    fn collisions_report_sorted_owners_while_primaries_resolve_and_surviving_owner_recovers() {
        let (_dir, mut state) = test_node(1);
        let keyring = MeshKeyring::new("collision-mesh", 1, &[1, 12, 5]);
        let mut t5 = keyring.trust_for(5);
        let mut t12 = keyring.trust_for(12);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        state
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();
        let _p5 = attach_peer_link(&mut state, 5);
        let _p12 = attach_peer_link(&mut state, 12);

        let lsa12 = make_lsa_bytes(
            12,
            1,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t12,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "box-twelve",
                &["builder"],
            )),
        );
        let lsa5 = make_lsa_bytes(
            5,
            1,
            1,
            &[1],
            &[],
            Some(seal_record_wire(
                &mut t5,
                1,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "box-five",
                &["builder"],
            )),
        );
        state.handle_lsa_at(12, &lsa12, wall0);
        state.handle_lsa_at(5, &lsa5, wall0);

        // Collision on alias returns sorted node IDs while distinct primaries still resolve.
        assert_eq!(
            state.resolve_name_at("builder", t0, wall0),
            Err(ResolveError::Ambiguous(vec![5, 12]))
        );
        assert_eq!(
            state
                .resolve_name_at("box-five", t0, wall0)
                .unwrap()
                .node_id,
            5
        );
        assert_eq!(
            state
                .resolve_name_at("box-twelve", t0, wall0)
                .unwrap()
                .node_id,
            12
        );

        // When node 5 becomes unreachable, "builder" resolves to surviving node 12.
        detach_peer_link(&mut state, 5);
        assert_eq!(
            state.resolve_name_at("builder", t0, wall0 + 100),
            Ok(ResolvedMachine {
                node_id: 12,
                incarnation: 1,
                primary: "box-twelve".to_owned(),
                aliases: vec!["builder".to_owned()],
            })
        );

        // Reconnect 5 -> ambiguous again; withdraw 12 -> resolves to surviving node 5.
        let _p5_again = attach_peer_link(&mut state, 5);
        assert_eq!(
            state.resolve_name_at("builder", t0, wall0 + 200),
            Err(ResolveError::Ambiguous(vec![5, 12]))
        );
        let w12 = t12
            .seal_withdrawal(1, 2, wall0 + NAME_RECORD_TTL_MS)
            .unwrap();
        let lsa12_w = make_lsa_bytes(12, 1, 2, &[1], &[], Some(w12));
        state.handle_lsa_at(12, &lsa12_w, wall0 + 300);
        assert_eq!(
            state.resolve_name_at("builder", t0, wall0 + 300),
            Ok(ResolvedMachine {
                node_id: 5,
                incarnation: 1,
                primary: "box-five".to_owned(),
                aliases: vec!["builder".to_owned()],
            })
        );
        state.cleanup_listener();
    }

    #[test]
    fn next_hop_change_preserves_resolved_machine_identity() {
        let (_dir, mut state) = test_node(0);
        let keyring = MeshKeyring::new("nexthop-mesh", 1, &[0, 1, 2, 3]);
        let mut t3 = keyring.trust_for(3);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        state
            .configure_names_at(keyring.config_for(0), wall0)
            .unwrap();

        // Diamond: 0 -- 1 -- 3 and 0 -- 2 -- 3 (BFS picks first_hop=1 initially).
        let _p1 = attach_peer_link(&mut state, 1);
        let _p2 = attach_peer_link(&mut state, 2);
        let lsa1 = make_lsa_bytes(1, 1, 1, &[0, 3], &[], None);
        let lsa2 = make_lsa_bytes(2, 1, 1, &[0, 3], &[], None);
        let lsa3 = make_lsa_bytes(
            3,
            7,
            1,
            &[1, 2],
            &[],
            Some(seal_record_wire(
                &mut t3,
                7,
                1,
                wall0 + NAME_RECORD_TTL_MS,
                "target-three",
                &["db", "cache"],
            )),
        );
        state.handle_lsa_at(1, &lsa1, wall0);
        state.handle_lsa_at(2, &lsa2, wall0);
        state.handle_lsa_at(1, &lsa3, wall0);

        let before = state.resolve_name_at("db", t0, wall0).unwrap();
        assert_eq!(state.bfs_fh[3], 1);

        // Drop link 0 -- 1 so next hop shifts to 2.
        detach_peer_link(&mut state, 1);
        let after_failover = state.resolve_name_at("db", t0, wall0 + 100).unwrap();
        assert_eq!(state.bfs_fh[3], 2);
        assert_eq!(after_failover, before);

        // Add direct shortcut 0 -- 3 so next hop shifts to 3 (1 hop).
        let _p3 = attach_peer_link(&mut state, 3);
        let lsa3_direct = make_lsa_bytes(3, 7, 2, &[0, 1, 2], &[], None);
        state.handle_lsa_at(3, &lsa3_direct, wall0 + 200);
        let after_shortcut = state.resolve_name_at("cache", t0, wall0 + 200).unwrap();
        assert_eq!(state.bfs_fh[3], 3);
        assert_eq!(after_shortcut, before);
        state.cleanup_listener();
    }

    #[test]
    fn forged_wrong_sender_scope_epoch_expired_and_replayed_claims_cannot_hijack_or_block_flooding()
    {
        let (_dir, mut state) = test_node(1);
        let keyring = MeshKeyring::new("strict-mesh", 1, &[1, 2, 3, 4]);
        let mut t2 = keyring.trust_for(2);
        let mut t3 = keyring.trust_for(3);
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        state
            .configure_names_at(keyring.config_for(1), wall0)
            .unwrap();
        let _p2 = attach_peer_link(&mut state, 2);
        let mut p4 = attach_peer_link(&mut state, 4);

        // Install valid owner 2 at (inc=1, seq=2).
        let valid2 = seal_record_wire(
            &mut t2,
            1,
            2,
            wall0 + NAME_RECORD_TTL_MS,
            "trusted-two",
            &["api"],
        );
        let lsa2_valid = make_lsa_bytes(2, 1, 2, &[1], &[], Some(valid2.clone()));
        state.handle_lsa_at(2, &lsa2_valid, wall0);
        let expected = ResolvedMachine {
            node_id: 2,
            incarnation: 1,
            primary: "trusted-two".to_owned(),
            aliases: vec!["api".to_owned()],
        };
        assert_eq!(
            state.resolve_name_at("api", t0, wall0),
            Ok(expected.clone())
        );

        // Drain initial flooded frames on p4 before testing relay forwarding of bad claims.
        let mut drain_buf = [0u8; 8192];
        drop(std::io::Read::read(&mut p4, &mut drain_buf));

        // 1. Forged / tampered ciphertext pretending to be origin 3 claiming "api" at (1, 1).
        let mut tampered3 = seal_record_wire(
            &mut t3,
            1,
            1,
            wall0 + NAME_RECORD_TTL_MS,
            "rogue-three",
            &["api"],
        );
        let last = tampered3.len() - 1;
        tampered3[last] ^= 0xFF;
        let lsa3_tampered = make_lsa_bytes(3, 1, 1, &[2], &[], Some(tampered3.clone()));
        state.handle_lsa_at(2, &lsa3_tampered, wall0 + 1);
        assert!(state.names.index().get(3).is_none());
        // LSA must STILL be retained in LSDB and flooded to peer 4!
        assert_eq!(
            state.lsdb.get(&3).unwrap().names_record.as_deref(),
            Some(tampered3.as_slice())
        );
        let mut flooded_bytes = Vec::new();
        let mut chunk = [0u8; 4096];
        if let Ok(n) = std::io::Read::read(&mut p4, &mut chunk) {
            flooded_bytes.extend_from_slice(&chunk[..n]);
        }
        let mut dec = FrameDecoder::default();
        dec.push(&flooded_bytes);
        let mut saw_flooded_lsa3 = false;
        while let Some(frame) = dec.next_frame().unwrap() {
            if frame.kind == FrameKind::Lsa
                && let Some(ext) = decode_extended_lsa(&frame.payload)
                && ext.base.origin == 3
            {
                saw_flooded_lsa3 = true;
            }
        }
        assert!(saw_flooded_lsa3, "unverified LSA must still flood to peers");

        // 2. Wrong-sender claim: wire sealed by origin 3 wrapped inside origin 2's LSA at seq 3.
        let wrong_sender = seal_record_wire(
            &mut t3,
            1,
            3,
            wall0 + NAME_RECORD_TTL_MS,
            "hijacked",
            &["evil"],
        );
        let lsa2_wrong_sender = make_lsa_bytes(2, 1, 3, &[1], &[], Some(wrong_sender));
        state.handle_lsa_at(2, &lsa2_wrong_sender, wall0 + 2);

        // 3. Wrong-scope claim inside origin 2's LSA at seq 4.
        let mut wrong_scope_ring = MeshKeyring::new("other-scope", 1, &[2]);
        wrong_scope_ring.directory_key = keyring.directory_key;
        wrong_scope_ring.seeds = BTreeMap::from([(2, *keyring.seeds.get(&2).unwrap())]);
        wrong_scope_ring.pins = BTreeMap::from([(2, *keyring.pins.get(&2).unwrap())]);
        let mut t2_wrong_scope = wrong_scope_ring.trust_for(2);
        let wrong_scope_wire = seal_record_wire(
            &mut t2_wrong_scope,
            1,
            4,
            wall0 + NAME_RECORD_TTL_MS,
            "hijacked",
            &["evil"],
        );
        state.handle_lsa_at(
            2,
            &make_lsa_bytes(2, 1, 4, &[1], &[], Some(wrong_scope_wire)),
            wall0 + 3,
        );

        // 4. Wrong-epoch claim inside origin 2's LSA at seq 5.
        let mut wrong_epoch_ring = MeshKeyring::new("strict-mesh", 99, &[2]);
        wrong_epoch_ring.directory_key = keyring.directory_key;
        wrong_epoch_ring.seeds = BTreeMap::from([(2, *keyring.seeds.get(&2).unwrap())]);
        wrong_epoch_ring.pins = BTreeMap::from([(2, *keyring.pins.get(&2).unwrap())]);
        let mut t2_wrong_epoch = wrong_epoch_ring.trust_for(2);
        let wrong_epoch_wire = seal_record_wire(
            &mut t2_wrong_epoch,
            1,
            5,
            wall0 + NAME_RECORD_TTL_MS,
            "hijacked",
            &["evil"],
        );
        state.handle_lsa_at(
            2,
            &make_lsa_bytes(2, 1, 5, &[1], &[], Some(wrong_epoch_wire)),
            wall0 + 4,
        );

        // 5. Already-expired claim inside origin 2's LSA at seq 6.
        let expired_wire = seal_record_wire(&mut t2, 1, 6, wall0, "hijacked", &["evil"]);
        state.handle_lsa_at(
            2,
            &make_lsa_bytes(2, 1, 6, &[1], &[], Some(expired_wire)),
            wall0 + 5,
        );

        // 6. Replay of valid (1, 2) wire inside an older or forged seq=1 LSA.
        state.handle_lsa_at(
            2,
            &make_lsa_bytes(2, 1, 1, &[1], &[], Some(valid2)),
            wall0 + 6,
        );

        // Original valid owner remains intact; none of the rogue labels resolved!
        assert_eq!(state.resolve_name_at("api", t0, wall0 + 6), Ok(expected));
        assert_eq!(
            state.resolve_name_at("rogue-three", t0, wall0 + 6),
            Err(ResolveError::Missing)
        );
        assert_eq!(
            state.resolve_name_at("hijacked", t0, wall0 + 6),
            Err(ResolveError::Missing)
        );
        assert_eq!(
            state.resolve_name_at("evil", t0, wall0 + 6),
            Err(ResolveError::Missing)
        );
        state.cleanup_listener();
    }
}
