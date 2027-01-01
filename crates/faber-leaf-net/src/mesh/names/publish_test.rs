use super::{LocalNameState, NAME_RECORD_TTL_MS, NAME_RENEW_INTERVAL_MS, NamePublishError};
use crate::mesh::names::auth::{
    AuthError, EnclosingLsa, NameTrust, NameTrustConfig, VerifiedPayload,
};
use crate::mesh::names::{MAX_ALIASES, MachineNames, NameError, NameLookup};
use faber_channel_wire::routing::decode_extended_lsa;
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{self, KeyPair};
use std::collections::BTreeMap;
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

fn generate_test_identity() -> ([u8; 32], [u8; 32]) {
    let seed = random_bytes_32();
    let keypair = signature::Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
    let pubkey: [u8; 32] = keypair.public_key().as_ref().try_into().unwrap();
    (seed, pubkey)
}

fn make_config(
    scope_id: &str,
    epoch: u64,
    local_origin: u16,
    signing_seed: [u8; 32],
    directory_key: [u8; 32],
    pins: BTreeMap<u16, [u8; 32]>,
) -> NameTrustConfig {
    NameTrustConfig {
        scope_id: scope_id.to_owned(),
        epoch,
        local_origin,
        signing_seed,
        directory_key,
        pins,
    }
}

fn make_two_node_configs(
    scope_id: &str,
    epoch: u64,
    origin_a: u16,
    origin_b: u16,
) -> (NameTrustConfig, NameTrustConfig) {
    let dir_key = random_non_zero_key();
    let (seed_a, pub_a) = generate_test_identity();
    let (seed_b, pub_b) = generate_test_identity();
    let pins = BTreeMap::from([(origin_a, pub_a), (origin_b, pub_b)]);
    (
        make_config(scope_id, epoch, origin_a, seed_a, dir_key, pins.clone()),
        make_config(scope_id, epoch, origin_b, seed_b, dir_key, pins),
    )
}

#[test]
fn local_name_state_default_off_and_validation_rollback() {
    let mut state = LocalNameState::new();
    assert!(!state.is_enabled());
    assert!(!state.is_active());
    assert!(!state.is_withdrawn());
    assert!(state.active_names().is_none());
    assert!(state.renewal_due().is_none());
    assert!(state.last_seal_error().is_none());
    assert!(state.trust().is_none());
    assert_eq!(state.index().active_len(), 0);
    assert!(!state.disable());

    let t0 = Instant::now();
    let wall0 = 1_700_000_000_000;
    assert!(state.seal_for_lsa(10, 1, 2, wall0, t0).is_none());

    // Set and clear before configure fail with NotConfigured and leave state disabled.
    assert_eq!(
        state.set("alpha", &[]),
        Err(NamePublishError::NotConfigured)
    );
    assert_eq!(state.clear(), Err(NamePublishError::NotConfigured));

    let (mut cfg_10, cfg_20) = make_two_node_configs("prod-mesh", 1, 10, 20);

    // Reject local_origin != my_id before mutating anything.
    assert_eq!(
        state.configure(10, cfg_20.clone()),
        Err(NamePublishError::OriginMismatch)
    );
    assert!(!state.is_enabled());

    // Reject invalid config (missing local pin).
    let mut bad_pins = cfg_10.clone();
    bad_pins.pins.remove(&10);
    assert!(matches!(
        state.configure(10, bad_pins),
        Err(NamePublishError::InvalidConfig(_))
    ));
    assert!(!state.is_enabled());

    // Valid configure succeeds without arming renewal timer.
    assert_eq!(state.configure(10, cfg_10.clone()), Ok(false));
    assert!(state.is_enabled());
    assert!(state.renewal_due().is_none());
    assert!(state.seal_for_lsa(10, 1, 2, wall0, t0).is_none());

    // Set valid names and seal once.
    let initial = state.set("Alpha", &["db-primary".to_owned()]).unwrap();
    assert_eq!(initial.primary(), "alpha");
    assert_eq!(initial.aliases(), &["db-primary"]);
    let wire_1 = state.seal_for_lsa(10, 1, 2, wall0, t0).unwrap();
    let expected_due = t0 + Duration::from_millis(NAME_RENEW_INTERVAL_MS);
    assert_eq!(state.renewal_due(), Some(expected_due));
    assert_eq!(state.cached_expires_at(), Some(wall0 + NAME_RECORD_TTL_MS));

    // Re-sealing the same (origin, incarnation, seq) reuses exact cached bytes.
    let wire_1_again = state
        .seal_for_lsa(10, 1, 2, wall0 + 5_000, t0 + Duration::from_secs(5))
        .unwrap();
    assert_eq!(wire_1, wire_1_again);
    assert_eq!(state.renewal_due(), Some(expected_due));

    // Invalid set (embedded dot or > MAX_ALIASES) preserves active names, cache, index, and timer.
    assert!(matches!(
        state.set("bad.label", &[]),
        Err(NamePublishError::InvalidNames(NameError::EmbeddedDot))
    ));
    let too_many: Vec<String> = (0..=MAX_ALIASES).map(|i| format!("a{i}")).collect();
    assert!(matches!(
        state.set("beta", &too_many),
        Err(NamePublishError::InvalidNames(
            NameError::TooManyAliases { .. }
        ))
    ));
    assert_eq!(state.active_names(), Some(&initial));
    assert_eq!(state.renewal_due(), Some(expected_due));
    assert_eq!(
        state.sealed_cache_version_for_test(),
        Some((1, 2, wall0 + NAME_RECORD_TTL_MS))
    );
    assert!(matches!(
        state.index().lookup("db-primary", wall0 + 1, |_| true),
        NameLookup::Found(rec) if rec.origin == 10
    ));

    // Invalid configure preserves existing active state completely.
    cfg_10.directory_key = [0u8; 32];
    assert!(matches!(
        state.configure(10, cfg_10),
        Err(NamePublishError::InvalidConfig(_))
    ));
    assert_eq!(
        state.configure(10, cfg_20),
        Err(NamePublishError::OriginMismatch)
    );
    assert_eq!(state.active_names(), Some(&initial));
    assert_eq!(state.renewal_due(), Some(expected_due));
    assert_eq!(
        state.sealed_cache_version_for_test(),
        Some((1, 2, wall0 + NAME_RECORD_TTL_MS))
    );
    assert!(matches!(
        state.index().lookup("alpha", wall0 + 1, |_| true),
        NameLookup::Found(rec) if rec.origin == 10
    ));
}

#[test]
fn local_name_state_redacts_secrets_and_labels_on_error() {
    let secret_seed = [0xA7u8; 32];
    let secret_dir_key = [0x5Cu8; 32];
    let kp = signature::Ed25519KeyPair::from_seed_unchecked(&secret_seed).unwrap();
    let pubkey: [u8; 32] = kp.public_key().as_ref().try_into().unwrap();
    let cfg = make_config(
        "secret-scope",
        7,
        10,
        secret_seed,
        secret_dir_key,
        BTreeMap::from([(10, pubkey)]),
    );

    let mut state = LocalNameState::new();
    assert_eq!(state.configure(10, cfg), Ok(false));
    let secret_primary = "super-secret-host";
    let secret_alias = "hidden-alias-99";
    state
        .set(secret_primary, &[secret_alias.to_owned()])
        .unwrap();
    state.set_forced_seal_error_for_test(Some(AuthError::NonceExhausted));

    let t0 = Instant::now();
    assert!(state.seal_for_lsa(10, 1, 2, 1_000, t0).is_none());
    let tag = state.last_seal_error().unwrap();
    assert_eq!(tag, "nonce_exhausted");
    assert!(!tag.contains(secret_primary));
    assert!(!tag.contains(secret_alias));
    assert!(state.renewal_due().is_none());

    for err in [
        NamePublishError::NotConfigured,
        NamePublishError::OriginMismatch,
        NamePublishError::InvalidConfig("pins must contain an entry for local_origin"),
        NamePublishError::InvalidNames(NameError::EmbeddedDot),
        NamePublishError::SealFailed(tag),
    ] {
        let msg = err.to_string();
        assert!(!msg.contains(secret_primary));
        assert!(!msg.contains(secret_alias));
        assert!(!msg.contains("a7"));
        assert!(!msg.contains("5c"));
    }
}

#[cfg(unix)]
mod node_tests {
    use super::*;
    use crate::channel::transport::ResolvedEndpoint;
    use crate::mesh::node::{MeshTimerKind, NodeState};
    use crate::mesh::router::lsa_payload_for_peer;
    use crate::mesh::types::NodeCmd;
    use faber_channel_wire::routing::{ExtendedLsaData, LsaData, encode_extended_lsa};
    use std::sync::mpsc;

    fn test_node(my_id: u16) -> (tempfile::TempDir, NodeState) {
        let dir = tempfile::Builder::new()
            .prefix("mesh-name-pub-")
            .tempdir_in("/tmp")
            .unwrap();
        let sock = dir.path().join("n.sock").to_string_lossy().into_owned();
        let state = NodeState::new_for_test(my_id, &ResolvedEndpoint::Unix(sock)).unwrap();
        (dir, state)
    }

    fn cmd_configure(
        state: &mut NodeState,
        config: NameTrustConfig,
    ) -> Result<(), NamePublishError> {
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::ConfigureNames { config, tx });
        rx.recv().unwrap()
    }

    fn cmd_set(
        state: &mut NodeState,
        primary: &str,
        aliases: &[&str],
    ) -> Result<MachineNames, NamePublishError> {
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::SetNames {
            primary: primary.to_owned(),
            aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
            tx,
        });
        rx.recv().unwrap()
    }

    fn cmd_clear(state: &mut NodeState) -> Result<bool, NamePublishError> {
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::ClearNames { tx });
        rx.recv().unwrap()
    }

    fn cmd_disable(state: &mut NodeState) -> bool {
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::DisableNames { tx });
        rx.recv().unwrap()
    }

    fn assert_no_name_renew_timer(state: &mut NodeState) {
        assert!(!state.name_renew_timer_armed);
        assert!(state.name_renew_scheduled_at.is_none());
        // Once LS/retry timers are inactive, deadlines must be completely empty.
        assert!(!state.lsa_timer_armed);
        assert!(!state.spf_timer_armed);
        assert!(!state.retry_timer_armed);
        assert!(state.deadlines.is_empty());
    }

    #[test]
    fn default_off_node_has_no_names_and_no_timers() {
        let (_dir, mut state) = test_node(10);
        assert!(!state.names.is_enabled());
        assert!(!state.names.is_active());
        assert!(state.names.active_names().is_none());
        assert!(state.names.renewal_due().is_none());
        let entry = state.lsdb.get(&10).unwrap();
        assert!(entry.names_record.is_none());
        assert_no_name_renew_timer(&mut state);
        state.cleanup_listener();
    }

    #[test]
    fn configure_rejects_bad_origin_and_pins_and_does_not_arm_timer_until_set() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, cfg_20) = make_two_node_configs("cluster-a", 1, 10, 20);

        assert_eq!(
            cmd_configure(&mut state, cfg_20),
            Err(NamePublishError::OriginMismatch)
        );
        assert!(!state.names.is_enabled());
        assert_no_name_renew_timer(&mut state);

        let mut bad_cfg = cfg_10.clone();
        bad_cfg.pins.insert(20, *cfg_10.pins.get(&10).unwrap());
        assert!(matches!(
            cmd_configure(&mut state, bad_cfg),
            Err(NamePublishError::InvalidConfig(_))
        ));
        assert!(!state.names.is_enabled());
        assert_no_name_renew_timer(&mut state);

        assert_eq!(cmd_configure(&mut state, cfg_10), Ok(()));
        assert!(state.names.is_enabled());
        assert!(!state.names.is_active());
        assert!(!state.name_renew_timer_armed);
        assert!(state.name_renew_scheduled_at.is_none());
        assert!(state.names.renewal_due().is_none());
        assert!(state.lsa_timer_armed);

        // Originating an LSA before `set` produces no names_record and arms no renewal timer.
        let t0 = Instant::now();
        state.originate_my_lsa_at(None, t0, 1_700_000_000_000);
        state.recompute_ls_routes_at(1_700_000_000_000);
        assert!(state.lsdb.get(&10).unwrap().names_record.is_none());
        assert_no_name_renew_timer(&mut state);
        state.cleanup_listener();
    }

    #[test]
    fn set_atomic_replacement_and_invalid_update_rollback() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, cfg_20) = make_two_node_configs("cluster-a", 1, 10, 20);
        let peer_trust = NameTrust::new(cfg_20).unwrap();
        let mut peer_index = crate::mesh::names::NameIndex::new();

        cmd_configure(&mut state, cfg_10).unwrap();
        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        let first = cmd_set(&mut state, "host-one", &["old-alias", "web"]).unwrap();
        assert_eq!(first.primary(), "host-one");
        assert!(state.my_lsa_dirty_since.is_some());
        state.originate_my_lsa_at(None, t0, wall0);

        let entry1 = state.lsdb.get(&10).unwrap().clone();
        let wire1 = entry1.names_record.clone().unwrap();
        let claim1 = peer_trust
            .verify_and_apply(
                &mut peer_index,
                EnclosingLsa {
                    origin: 10,
                    incarnation: entry1.incarnation,
                    seq: entry1.seq,
                },
                &wire1,
                wall0 + 1,
            )
            .unwrap();
        assert_eq!(claim1.payload, VerifiedPayload::Record(first.clone()));
        assert!(matches!(
            peer_index.lookup("old-alias", wall0 + 1, |_| true),
            NameLookup::Found(r) if r.origin == 10
        ));

        // Atomic replacement removes old primary and aliases in a single LSA.
        let second = cmd_set(&mut state, "host-two", &["web", "api"]).unwrap();
        let t1 = t0 + Duration::from_secs(5);
        let wall1 = wall0 + 5_000;
        state.originate_my_lsa_at(None, t1, wall1);
        let entry2 = state.lsdb.get(&10).unwrap().clone();
        let wire2 = entry2.names_record.clone().unwrap();
        peer_trust
            .verify_and_apply(
                &mut peer_index,
                EnclosingLsa {
                    origin: 10,
                    incarnation: entry2.incarnation,
                    seq: entry2.seq,
                },
                &wire2,
                wall1 + 1,
            )
            .unwrap();
        assert!(matches!(
            peer_index.lookup("old-alias", wall1 + 1, |_| true),
            NameLookup::Missing
        ));
        assert!(matches!(
            peer_index.lookup("host-one", wall1 + 1, |_| true),
            NameLookup::Missing
        ));
        assert!(matches!(
            peer_index.lookup("host-two", wall1 + 1, |_| true),
            NameLookup::Found(r) if r.origin == 10
        ));
        assert!(matches!(
            peer_index.lookup("api", wall1 + 1, |_| true),
            NameLookup::Found(r) if r.origin == 10
        ));

        // Invalid update rolls back completely without dirtying LSA or mutating cache/index/timer.
        let seq_before = state.my_lsa_seq;
        let cache_before = state.names.sealed_cache_version_for_test();
        let due_before = state.names.renewal_due();
        assert!(matches!(
            cmd_set(&mut state, "-invalid", &[]),
            Err(NamePublishError::InvalidNames(NameError::InvalidHyphen))
        ));
        let too_many = vec!["x"; MAX_ALIASES + 1];
        assert!(matches!(
            cmd_set(&mut state, "valid", &too_many),
            Err(NamePublishError::InvalidNames(
                NameError::TooManyAliases { .. }
            ))
        ));
        assert!(state.my_lsa_dirty_since.is_none());
        assert_eq!(state.my_lsa_seq, seq_before);
        assert_eq!(state.names.active_names(), Some(&second));
        assert_eq!(state.names.sealed_cache_version_for_test(), cache_before);
        assert_eq!(state.names.renewal_due(), due_before);
        assert!(matches!(
            state.names.index().lookup("host-two", wall1 + 1, |_| true),
            NameLookup::Found(r) if r.origin == 10
        ));
        state.cleanup_listener();
    }

    #[test]
    fn clear_emits_verifiable_withdrawal_tombstone_and_cancels_renewal_timer() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, cfg_20) = make_two_node_configs("cluster-a", 1, 10, 20);
        let peer_trust = NameTrust::new(cfg_20).unwrap();
        let mut peer_index = crate::mesh::names::NameIndex::new();

        cmd_configure(&mut state, cfg_10).unwrap();
        assert_eq!(cmd_clear(&mut state), Ok(false));

        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;
        cmd_set(&mut state, "node-ten", &["alias-ten"]).unwrap();
        state.originate_my_lsa_at(None, t0, wall0);
        let e1 = state.lsdb.get(&10).unwrap().clone();
        peer_trust
            .verify_and_apply(
                &mut peer_index,
                EnclosingLsa {
                    origin: 10,
                    incarnation: e1.incarnation,
                    seq: e1.seq,
                },
                e1.names_record.as_ref().unwrap(),
                wall0 + 1,
            )
            .unwrap();
        assert!(state.name_renew_timer_armed);

        // Clear transitions to Withdrawn, marks LSA dirty, and cancels NameRenew timer.
        assert_eq!(cmd_clear(&mut state), Ok(true));
        assert!(state.names.is_withdrawn());
        assert!(state.names.active_names().is_none());
        assert!(state.names.renewal_due().is_none());
        assert!(!state.name_renew_timer_armed);
        assert!(state.my_lsa_dirty_since.is_some());
        assert_eq!(cmd_clear(&mut state), Ok(false));

        let t1 = t0 + Duration::from_secs(10);
        let wall1 = wall0 + 10_000;
        state.originate_my_lsa_at(None, t1, wall1);
        state.recompute_ls_routes_at(wall1);
        assert_no_name_renew_timer(&mut state);

        let e2 = state.lsdb.get(&10).unwrap().clone();
        let tombstone = e2.names_record.clone().unwrap();
        let verified = peer_trust
            .verify_and_apply(
                &mut peer_index,
                EnclosingLsa {
                    origin: 10,
                    incarnation: e2.incarnation,
                    seq: e2.seq,
                },
                &tombstone,
                wall1 + 1,
            )
            .unwrap();
        assert_eq!(verified.payload, VerifiedPayload::Withdrawal);
        assert_eq!(peer_index.active_len(), 0);
        assert!(peer_index.is_withdrawn(10));
        assert_eq!(state.names.index().active_len(), 0);
        assert!(state.names.index().is_withdrawn(10));
        state.cleanup_listener();
    }

    #[test]
    fn disable_and_stop_teardown_timers_trust_index_and_subsequent_lsas() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, _) = make_two_node_configs("cluster-a", 1, 10, 20);
        cmd_configure(&mut state, cfg_10.clone()).unwrap();
        cmd_set(&mut state, "ephemeral", &["e1"]).unwrap();

        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;
        state.originate_my_lsa_at(None, t0, wall0);
        state.recompute_ls_routes_at(wall0);
        assert!(state.name_renew_timer_armed);
        assert_eq!(state.deadlines.len(), 1);
        assert_eq!(state.names.index().active_len(), 1);

        // Disable tears down trust, index, and timer, and marks LSA dirty so next LSA drops names_record.
        assert!(cmd_disable(&mut state));
        assert!(!cmd_disable(&mut state));
        assert!(!state.names.is_enabled());
        assert!(!state.names.is_active());
        assert_eq!(state.names.index().active_len(), 0);
        assert!(!state.name_renew_timer_armed);
        assert!(state.my_lsa_dirty_since.is_some());

        state.originate_my_lsa_at(None, t0 + Duration::from_secs(1), wall0 + 1_000);
        state.recompute_ls_routes_at(wall0 + 1_000);
        assert_no_name_renew_timer(&mut state);
        let entry = state.lsdb.get(&10).unwrap();
        assert!(entry.names_record.is_none());
        let decoded = decode_extended_lsa(&entry.raw_payload).unwrap();
        assert!(decoded.names_record.is_none());

        // Re-enable, originate with armed timer, then test NodeCmd::Stop teardown.
        cmd_configure(&mut state, cfg_10).unwrap();
        cmd_set(&mut state, "ephemeral-2", &[]).unwrap();
        state.originate_my_lsa_at(None, t0 + Duration::from_secs(2), wall0 + 2_000);
        state.recompute_ls_routes_at(wall0 + 2_000);
        assert!(state.name_renew_timer_armed);
        assert_eq!(state.deadlines.len(), 1);

        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::Stop { tx });
        rx.recv().unwrap();
        assert!(state.stopping);
        assert!(!state.names.is_enabled());
        assert!(!state.names.is_active());
        assert_eq!(state.names.index().active_len(), 0);
        assert_no_name_renew_timer(&mut state);
    }

    #[test]
    fn injected_time_60s_renewal_reoriginates_and_reschedules_without_sleep() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, cfg_20) = make_two_node_configs("cluster-a", 1, 10, 20);
        let peer_trust = NameTrust::new(cfg_20).unwrap();
        let mut peer_index = crate::mesh::names::NameIndex::new();

        cmd_configure(&mut state, cfg_10).unwrap();
        cmd_set(&mut state, "renew-node", &["rn"]).unwrap();

        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;
        state.originate_my_lsa_at(None, t0, wall0);
        state.recompute_ls_routes_at(wall0);

        let e1 = state.lsdb.get(&10).unwrap().clone();
        let wire1 = e1.names_record.clone().unwrap();
        let due1 = t0 + Duration::from_millis(NAME_RENEW_INTERVAL_MS);
        assert_eq!(state.names.renewal_due(), Some(due1));
        assert_eq!(state.name_renew_scheduled_at, Some(due1));
        assert_eq!(state.deadlines.next_deadline(), Some(due1));
        assert_eq!(
            state.names.cached_expires_at(),
            Some(wall0 + NAME_RECORD_TTL_MS)
        );

        // At 59s, NameRenew has not expired yet.
        let t_59 = t0 + Duration::from_secs(59);
        state.fire_expired_timers_at(t_59, wall0 + 59_000);
        assert_eq!(state.my_lsa_seq, e1.seq);
        assert!(state.name_renew_timer_armed);

        // At 60s, NameRenew fires, originates seq+1 with fresh 120s TTL & ciphertext, and reschedules +60s.
        let t_60 = due1;
        let wall_60 = wall0 + NAME_RENEW_INTERVAL_MS;
        state.fire_expired_timers_at(t_60, wall_60);
        state.recompute_ls_routes_at(wall_60);

        let e2 = state.lsdb.get(&10).unwrap().clone();
        assert_eq!(e2.seq, e1.seq + 1);
        let wire2 = e2.names_record.clone().unwrap();
        assert_ne!(wire1, wire2);
        let due2 = t_60 + Duration::from_millis(NAME_RENEW_INTERVAL_MS);
        assert_eq!(state.names.renewal_due(), Some(due2));
        assert_eq!(state.name_renew_scheduled_at, Some(due2));
        assert_eq!(state.deadlines.next_deadline(), Some(due2));
        assert_eq!(
            state.names.cached_expires_at(),
            Some(wall_60 + NAME_RECORD_TTL_MS)
        );

        let claim2 = peer_trust
            .verify_and_apply(
                &mut peer_index,
                EnclosingLsa {
                    origin: 10,
                    incarnation: e2.incarnation,
                    seq: e2.seq,
                },
                &wire2,
                wall_60 + 1,
            )
            .unwrap();
        assert_eq!(claim2.expires_at, wall_60 + NAME_RECORD_TTL_MS);

        // Advancing another 60s renews again to seq+2.
        let t_120 = due2;
        let wall_120 = wall_60 + NAME_RENEW_INTERVAL_MS;
        state.fire_expired_timers_at(t_120, wall_120);
        state.recompute_ls_routes_at(wall_120);
        let e3 = state.lsdb.get(&10).unwrap().clone();
        assert_eq!(e3.seq, e2.seq + 1);
        assert_eq!(
            state.names.cached_expires_at(),
            Some(wall_120 + NAME_RECORD_TTL_MS)
        );
        assert_eq!(
            state.deadlines.next_deadline(),
            Some(t_120 + Duration::from_millis(NAME_RENEW_INTERVAL_MS))
        );
        state.cleanup_listener();
    }

    #[test]
    fn route_changes_seal_once_per_seq_and_reuse_across_neighbor_projections() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, _) = make_two_node_configs("cluster-a", 1, 10, 20);
        cmd_configure(&mut state, cfg_10).unwrap();
        cmd_set(&mut state, "router-a", &["ra"]).unwrap();

        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;

        // Originate LSA for route change 1.
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::AddRoute {
            route: "svc.one".to_owned(),
            tx,
        });
        assert!(rx.recv().unwrap());
        state.originate_my_lsa_at(None, t0, wall0);
        let entry1 = state.lsdb.get(&10).unwrap().clone();
        let sealed1 = entry1.names_record.clone().unwrap();

        // Repeated projections for heterogeneous peers reuse identical sealed bytes without re-sealing.
        let full_a = decode_extended_lsa(&lsa_payload_for_peer(&entry1, true, true)).unwrap();
        let full_b = decode_extended_lsa(&lsa_payload_for_peer(&entry1, true, true)).unwrap();
        assert_eq!(full_a.names_record.as_deref(), Some(sealed1.as_slice()));
        assert_eq!(full_b.names_record.as_deref(), Some(sealed1.as_slice()));
        let ep_only = decode_extended_lsa(&lsa_payload_for_peer(&entry1, true, false)).unwrap();
        assert!(ep_only.names_record.is_none());
        let legacy = decode_extended_lsa(&lsa_payload_for_peer(&entry1, false, true)).unwrap();
        assert!(legacy.names_record.is_none());

        // Calling seal_for_lsa again for the same (incarnation, seq) returns identical bytes (no extra nonce).
        let cached = state
            .names
            .seal_for_lsa(
                10,
                entry1.incarnation,
                entry1.seq,
                wall0 + 5_000,
                t0 + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(cached, sealed1);

        // Route change 2 originates a new seq and seals once for that seq, updating NameRenew deadline.
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::AddRoute {
            route: "svc.two".to_owned(),
            tx,
        });
        assert!(rx.recv().unwrap());
        let t1 = t0 + Duration::from_secs(10);
        let wall1 = wall0 + 10_000;
        state.originate_my_lsa_at(None, t1, wall1);
        state.recompute_ls_routes_at(wall1);
        let entry2 = state.lsdb.get(&10).unwrap().clone();
        assert_eq!(entry2.seq, entry1.seq + 1);
        assert_ne!(entry2.names_record, entry1.names_record);
        let due1 = t1 + Duration::from_millis(NAME_RENEW_INTERVAL_MS);
        assert_eq!(state.deadlines.next_deadline(), Some(due1));
        assert_eq!(state.deadlines.len(), 1);
        let _ = MeshTimerKind::NameRenew;
        state.cleanup_listener();
    }

    #[test]
    fn incarnation_bump_reseals_under_new_incarnation() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, cfg_20) = make_two_node_configs("cluster-a", 1, 10, 20);
        let peer_trust = NameTrust::new(cfg_20).unwrap();
        let mut peer_index = crate::mesh::names::NameIndex::new();

        cmd_configure(&mut state, cfg_10).unwrap();
        cmd_set(&mut state, "inc-node", &["inc-alias"]).unwrap();

        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;
        state.originate_my_lsa_at(None, t0, wall0);
        let inc0 = state.my_incarnation;

        // Simulate receiving a higher-incarnation LSA claiming origin == my_id.
        let foreign_self = encode_extended_lsa(&ExtendedLsaData {
            base: LsaData {
                origin: 10,
                incarnation: inc0 + 5,
                seq: 1,
                neighbors: Vec::new(),
                routes: Vec::new(),
                endpoints: Vec::new(),
            },
            names_record: None,
        })
        .unwrap();
        state.handle_lsa(20, &foreign_self);
        assert_eq!(state.my_incarnation, inc0 + 6);
        assert!(state.my_lsa_dirty_since.is_some());

        let t1 = t0 + Duration::from_secs(1);
        let wall1 = wall0 + 1_000;
        state.originate_my_lsa_at(None, t1, wall1);
        let entry = state.lsdb.get(&10).unwrap().clone();
        assert_eq!(entry.incarnation, inc0 + 6);
        let verified = peer_trust
            .verify_and_apply(
                &mut peer_index,
                EnclosingLsa {
                    origin: 10,
                    incarnation: entry.incarnation,
                    seq: entry.seq,
                },
                entry.names_record.as_ref().unwrap(),
                wall1 + 1,
            )
            .unwrap();
        assert_eq!(verified.incarnation, inc0 + 6);
        assert!(matches!(
            peer_index.lookup("inc-node", wall1 + 1, |_| true),
            NameLookup::Found(r) if r.incarnation == inc0 + 6
        ));
        state.cleanup_listener();
    }

    #[test]
    fn seal_failure_preserves_routing_redacts_error_and_clears_renew_timer() {
        let (_dir, mut state) = test_node(10);
        let (cfg_10, _) = make_two_node_configs("cluster-a", 1, 10, 20);
        cmd_configure(&mut state, cfg_10).unwrap();
        cmd_set(&mut state, "sensitive-host", &["sensitive-alias"]).unwrap();

        let t0 = Instant::now();
        let wall0 = 1_700_000_000_000;
        state.originate_my_lsa_at(None, t0, wall0);
        state.recompute_ls_routes_at(wall0);
        assert!(state.name_renew_timer_armed);

        // Simulate nonce exhaustion on the next route change.
        state
            .names
            .set_forced_seal_error_for_test(Some(AuthError::NonceExhausted));
        let (tx, rx) = mpsc::channel();
        state.handle_cmd(NodeCmd::AddRoute {
            route: "core.route".to_owned(),
            tx,
        });
        assert!(rx.recv().unwrap());

        let t1 = t0 + Duration::from_secs(2);
        let wall1 = wall0 + 2_000;
        state.originate_my_lsa_at(None, t1, wall1);
        state.recompute_ls_routes_at(wall1);

        let expected_internal =
            crate::mesh::names::delivery::internal_delivery_route(10, state.my_incarnation);
        let entry = state.lsdb.get(&10).unwrap();
        assert_eq!(
            entry.routes,
            vec![expected_internal, "core.route".to_owned()]
        );
        assert!(entry.names_record.is_none());
        assert!(state.best_routes.contains_key("core.route"));
        let err_tag = state.names.last_seal_error().unwrap();
        assert_eq!(err_tag, "nonce_exhausted");
        assert!(!err_tag.contains("sensitive"));
        assert_no_name_renew_timer(&mut state);
        state.cleanup_listener();
    }
}
