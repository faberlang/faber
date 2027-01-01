use super::{
    AEAD_TAG_LEN, AuthError, EnclosingLsa, MAX_SCOPE_ID_LEN, NameTrust, NameTrustConfig,
    OUTER_HEADER_LEN, PAYLOAD_KIND_RECORD, VerifiedPayload, derive_aead_key, encode_outer_header,
    make_nonce,
};
use crate::mesh::names::{MachineNames, NameError, NameIndex, NameLookup};
use faber_channel_wire::routing::MAX_LSA_NAMES_RECORD;
use ring::aead;
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{self, KeyPair};
use std::collections::BTreeMap;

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

fn make_trust(
    scope_id: &str,
    epoch: u64,
    local_origin: u16,
    signing_seed: [u8; 32],
    directory_key: [u8; 32],
    pins: BTreeMap<u16, [u8; 32]>,
) -> NameTrust {
    NameTrust::new(NameTrustConfig {
        scope_id: scope_id.to_owned(),
        epoch,
        local_origin,
        signing_seed,
        directory_key,
        pins,
    })
    .unwrap()
}

fn seal_custom_inner_body(
    directory_key: &[u8; 32],
    outer_scope_id: &str,
    outer_epoch: u64,
    outer_origin: u16,
    nonce_seq: u64,
    signer: &signature::Ed25519KeyPair,
    inner_body: &[u8],
) -> Vec<u8> {
    let mut session_salt = [0u8; 16];
    SystemRandom::new().fill(&mut session_salt).unwrap();

    let mut in_out = inner_body.to_vec();
    let sig = signer.sign(&in_out);
    in_out.extend_from_slice(sig.as_ref());

    let header = encode_outer_header(outer_origin, outer_epoch, session_salt, nonce_seq);
    let key = derive_aead_key(
        directory_key,
        &session_salt,
        outer_scope_id,
        outer_epoch,
        outer_origin,
    )
    .unwrap();
    key.seal_in_place_append_tag(make_nonce(nonce_seq), aead::Aad::from(&header), &mut in_out)
        .unwrap();

    let mut wire = Vec::with_capacity(OUTER_HEADER_LEN + in_out.len());
    wire.extend_from_slice(&header);
    wire.extend_from_slice(&in_out);
    wire
}

fn build_raw_inner_body(
    scope_id: &str,
    epoch: u64,
    origin: u16,
    incarnation: u64,
    seq: u64,
    expires_at: u64,
    payload_kind: u8,
    primary: Option<&str>,
    aliases: &[&str],
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"FNMS\x01");
    body.extend_from_slice(&u16::try_from(scope_id.len()).unwrap().to_le_bytes());
    body.extend_from_slice(scope_id.as_bytes());
    body.extend_from_slice(&epoch.to_le_bytes());
    body.extend_from_slice(&origin.to_le_bytes());
    body.extend_from_slice(&incarnation.to_le_bytes());
    body.extend_from_slice(&seq.to_le_bytes());
    body.extend_from_slice(&expires_at.to_le_bytes());
    body.push(payload_kind);
    if let Some(p) = primary {
        body.push(u8::try_from(p.len()).unwrap());
        body.extend_from_slice(p.as_bytes());
        body.push(u8::try_from(aliases.len()).unwrap());
        for a in aliases {
            body.push(u8::try_from(a.len()).unwrap());
            body.extend_from_slice(a.as_bytes());
        }
    }
    body
}

#[test]
fn config_validation_rejects_invalid_inputs_and_redacts_secrets() {
    let dir_key = random_non_zero_key();
    let (seed_a, pub_a) = generate_test_identity();
    let (_seed_b, pub_b) = generate_test_identity();

    // Empty scope_id rejected.
    let err = NameTrust::new(NameTrustConfig {
        scope_id: String::new(),
        epoch: 1,
        local_origin: 1,
        signing_seed: seed_a,
        directory_key: dir_key,
        pins: BTreeMap::from([(1, pub_a)]),
    })
    .unwrap_err();
    assert!(matches!(err, AuthError::InvalidConfig(_)));

    // Overly long scope_id rejected.
    let err = NameTrust::new(NameTrustConfig {
        scope_id: "s".repeat(MAX_SCOPE_ID_LEN + 1),
        epoch: 1,
        local_origin: 1,
        signing_seed: seed_a,
        directory_key: dir_key,
        pins: BTreeMap::from([(1, pub_a)]),
    })
    .unwrap_err();
    assert!(matches!(err, AuthError::InvalidConfig(_)));

    // All-zero directory_key rejected.
    let err = NameTrust::new(NameTrustConfig {
        scope_id: "mesh-alpha".to_owned(),
        epoch: 1,
        local_origin: 1,
        signing_seed: seed_a,
        directory_key: [0u8; 32],
        pins: BTreeMap::from([(1, pub_a)]),
    })
    .unwrap_err();
    assert!(matches!(err, AuthError::InvalidConfig(_)));

    // Missing local_origin pin rejected.
    let err = NameTrust::new(NameTrustConfig {
        scope_id: "mesh-alpha".to_owned(),
        epoch: 1,
        local_origin: 1,
        signing_seed: seed_a,
        directory_key: dir_key,
        pins: BTreeMap::from([(2, pub_b)]),
    })
    .unwrap_err();
    assert!(matches!(err, AuthError::InvalidConfig(_)));

    // Mismatched local_origin pin rejected.
    let err = NameTrust::new(NameTrustConfig {
        scope_id: "mesh-alpha".to_owned(),
        epoch: 1,
        local_origin: 1,
        signing_seed: seed_a,
        directory_key: dir_key,
        pins: BTreeMap::from([(1, pub_b)]),
    })
    .unwrap_err();
    assert!(matches!(err, AuthError::InvalidConfig(_)));

    // Duplicate public key across two origins rejected.
    let err = NameTrust::new(NameTrustConfig {
        scope_id: "mesh-alpha".to_owned(),
        epoch: 1,
        local_origin: 1,
        signing_seed: seed_a,
        directory_key: dir_key,
        pins: BTreeMap::from([(1, pub_a), (2, pub_a)]),
    })
    .unwrap_err();
    assert!(matches!(err, AuthError::InvalidConfig(_)));

    // Valid config and Debug secret redaction.
    let cfg = NameTrustConfig {
        scope_id: "mesh-alpha".to_owned(),
        epoch: 4,
        local_origin: 7,
        signing_seed: seed_a,
        directory_key: dir_key,
        pins: BTreeMap::from([(7, pub_a), (8, pub_b)]),
    };
    let cfg_debug = format!("{cfg:?}");
    assert!(cfg_debug.contains("signing_seed: \"<redacted>\""));
    assert!(cfg_debug.contains("directory_key: \"<redacted>\""));
    assert!(!cfg_debug.contains(&format!("{seed_a:?}")));
    assert!(!cfg_debug.contains(&format!("{dir_key:?}")));

    let trust = NameTrust::new(cfg).unwrap();
    let trust_debug = format!("{trust:?}");
    assert!(trust_debug.contains("signer: \"<redacted>\""));
    assert!(trust_debug.contains("directory_key: \"<redacted>\""));
    assert!(!trust_debug.contains(&format!("{seed_a:?}")));
    assert!(!trust_debug.contains(&format!("{dir_key:?}")));

    assert_eq!(trust.scope_id(), "mesh-alpha");
    assert_eq!(trust.epoch(), 4);
    assert_eq!(trust.local_origin(), 7);
    assert_eq!(trust.local_public_key(), pub_a);
    assert!(trust.has_pin(7));
    assert!(trust.has_pin(8));
    assert!(!trust.has_pin(9));
    assert_eq!(trust.pins().len(), 2);
}

#[test]
fn round_trip_record_and_withdrawal_with_opaque_wire_and_index_lookup() {
    let dir_key = random_non_zero_key();
    let (seed_7, pub_7) = generate_test_identity();
    let (seed_9, pub_9) = generate_test_identity();
    let pins = BTreeMap::from([(7, pub_7), (9, pub_9)]);

    let mut writer = make_trust("cluster-west", 3, 7, seed_7, dir_key, pins.clone());
    let reader = make_trust("cluster-west", 3, 9, seed_9, dir_key, pins);

    let names = MachineNames::new("Worker-7.", &["compile", "BUILDER"]).unwrap();
    let wire_record = writer.seal_record(10, 1, 500, &names).unwrap();

    // Wire exposes zero plaintext labels.
    for secret_label in [b"worker-7".as_slice(), b"builder", b"compile"] {
        assert!(
            !wire_record
                .windows(secret_label.len())
                .any(|w| w == secret_label),
            "wire leaked plaintext label"
        );
    }

    let mut index = NameIndex::new();
    let enclosing_rec = EnclosingLsa {
        origin: 7,
        incarnation: 10,
        seq: 1,
    };
    let claim = reader
        .verify_and_apply(&mut index, enclosing_rec, &wire_record, 100)
        .unwrap();
    assert_eq!(claim.origin, 7);
    assert_eq!(claim.incarnation, 10);
    assert_eq!(claim.seq, 1);
    assert_eq!(claim.expires_at, 500);
    assert_eq!(claim.payload, VerifiedPayload::Record(names.clone()));

    assert!(matches!(
        index.lookup("worker-7", 100, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 7
    ));
    assert!(matches!(
        index.lookup("builder", 100, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 7
    ));
    assert!(matches!(
        index.lookup("compile", 100, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 7
    ));

    // Idempotent redelivery at same (incarnation, seq) succeeds cleanly.
    let reapplied = reader
        .verify_and_apply(&mut index, enclosing_rec, &wire_record, 120)
        .unwrap();
    assert_eq!(reapplied.payload, VerifiedPayload::Record(names));

    // Withdrawal clears active record and lookup misses.
    let wire_withdraw = writer.seal_withdrawal(10, 2, 500).unwrap();
    let enclosing_wd = EnclosingLsa {
        origin: 7,
        incarnation: 10,
        seq: 2,
    };
    let wd_claim = reader
        .verify_and_apply(&mut index, enclosing_wd, &wire_withdraw, 150)
        .unwrap();
    assert_eq!(wd_claim.payload, VerifiedPayload::Withdrawal);
    assert_eq!(index.lookup("worker-7", 150, |_| true), NameLookup::Missing);
    assert_eq!(index.lookup("builder", 150, |_| true), NameLookup::Missing);
    assert_eq!(index.lookup("compile", 150, |_| true), NameLookup::Missing);
    assert!(index.is_withdrawn(7));
}

#[test]
fn wrong_sender_and_forged_signature_rejected_without_mutating_index() {
    let dir_key = random_non_zero_key();
    let (seed_a, pub_a) = generate_test_identity();
    let (seed_b, pub_b) = generate_test_identity();
    let (rogue_seed, _rogue_pub) = generate_test_identity();
    let pins = BTreeMap::from([(1, pub_a), (2, pub_b)]);

    let mut trust_a = make_trust("prod", 1, 1, seed_a, dir_key, pins.clone());
    let trust_b = make_trust("prod", 1, 2, seed_b, dir_key, pins);

    let mut index = NameIndex::new();
    let baseline = MachineNames::new("node-b", &["api"]).unwrap();
    let mut b_writer = make_trust(
        "prod",
        1,
        2,
        seed_b,
        dir_key,
        BTreeMap::from([(1, pub_a), (2, pub_b)]),
    );
    let valid_b = b_writer.seal_record(1, 1, 1000, &baseline).unwrap();
    trust_b
        .verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 2,
                incarnation: 1,
                seq: 1,
            },
            &valid_b,
            10,
        )
        .unwrap();
    let snapshot = index.clone();

    // Origin 1 seals a record, then it's presented as enclosing origin 2 -> EnclosingMismatch.
    let wire_a = trust_a
        .seal_record(1, 2, 1000, &MachineNames::single("spoof").unwrap())
        .unwrap();
    let err = trust_b
        .verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 2,
                incarnation: 1,
                seq: 2,
            },
            &wire_a,
            10,
        )
        .unwrap_err();
    assert_eq!(err, AuthError::EnclosingMismatch);
    assert_eq!(index, snapshot);

    // Rogue keypair encrypts under shared directory_key claiming origin 2 -> SignatureInvalid.
    let rogue_signer = signature::Ed25519KeyPair::from_seed_unchecked(&rogue_seed).unwrap();
    let body = build_raw_inner_body(
        "prod",
        1,
        2,
        1,
        2,
        1000,
        PAYLOAD_KIND_RECORD,
        Some("hijack"),
        &[],
    );
    let forged = seal_custom_inner_body(&dir_key, "prod", 1, 2, 1, &rogue_signer, &body);
    let err = trust_b
        .verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 2,
                incarnation: 1,
                seq: 2,
            },
            &forged,
            10,
        )
        .unwrap_err();
    assert_eq!(err, AuthError::SignatureInvalid);
    assert_eq!(index, snapshot);
}

#[test]
fn wrong_membership_directory_key_or_scope_rejected_without_mutating_index() {
    let dir_key_1 = random_non_zero_key();
    let dir_key_2 = random_non_zero_key();
    let (seed_1, pub_1) = generate_test_identity();
    let (seed_2, pub_2) = generate_test_identity();
    let pins = BTreeMap::from([(1, pub_1), (2, pub_2)]);

    let mut writer = make_trust("scope-a", 1, 1, seed_1, dir_key_1, pins.clone());
    let wrong_key_reader = make_trust("scope-a", 1, 2, seed_2, dir_key_2, pins.clone());
    let wrong_scope_reader = make_trust("scope-b", 1, 2, seed_2, dir_key_1, pins);

    let wire = writer
        .seal_record(1, 1, 500, &MachineNames::single("worker-1").unwrap())
        .unwrap();
    let enclosing = EnclosingLsa {
        origin: 1,
        incarnation: 1,
        seq: 1,
    };

    let mut index = NameIndex::new();
    assert_eq!(
        wrong_key_reader.verify_and_apply(&mut index, enclosing, &wire, 10),
        Err(AuthError::DecryptionFailed)
    );
    assert_eq!(index.active_len(), 0);

    assert_eq!(
        wrong_scope_reader.verify_and_apply(&mut index, enclosing, &wire, 10),
        Err(AuthError::DecryptionFailed)
    );
    assert_eq!(index.active_len(), 0);

    // Even if outer HKDF used the reader's scope, mismatched inner scope_id is rejected.
    let signer = signature::Ed25519KeyPair::from_seed_unchecked(&seed_1).unwrap();
    let inner_wrong_scope = build_raw_inner_body(
        "scope-a",
        1,
        1,
        1,
        1,
        500,
        PAYLOAD_KIND_RECORD,
        Some("worker-1"),
        &[],
    );
    let crafted =
        seal_custom_inner_body(&dir_key_1, "scope-b", 1, 1, 1, &signer, &inner_wrong_scope);
    assert_eq!(
        wrong_scope_reader.verify_and_apply(&mut index, enclosing, &crafted, 10),
        Err(AuthError::ScopeMismatch)
    );
    assert_eq!(index.active_len(), 0);
}

#[test]
fn tampering_header_ciphertext_tag_truncation_trailing_and_noncanonical_rejected() {
    let dir_key = random_non_zero_key();
    let (seed_1, pub_1) = generate_test_identity();
    let pins = BTreeMap::from([(1, pub_1)]);
    let mut trust = make_trust("prod", 1, 1, seed_1, dir_key, pins);

    let wire = trust
        .seal_record(
            5,
            3,
            500,
            &MachineNames::new("worker-1", &["alpha", "zeta"]).unwrap(),
        )
        .unwrap();
    let enclosing = EnclosingLsa {
        origin: 1,
        incarnation: 5,
        seq: 3,
    };
    let mut index = NameIndex::new();

    // Flip bit in outer header (AAD: session_salt byte 15).
    let mut bad_aad = wire.clone();
    bad_aad[15] ^= 0x01;
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &bad_aad, 10),
        Err(AuthError::DecryptionFailed)
    );
    assert_eq!(index.active_len(), 0);

    // Flip bit in nonce_seq (AAD byte 30, keeping non-zero -> DecryptionFailed).
    let mut bad_nonce = wire.clone();
    bad_nonce[30] ^= 0x02;
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &bad_nonce, 10),
        Err(AuthError::DecryptionFailed)
    );
    assert_eq!(index.active_len(), 0);

    // Zero nonce_seq in header rejected as MalformedEnvelope.
    let mut zero_nonce = wire.clone();
    zero_nonce[30..38].fill(0);
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &zero_nonce, 10),
        Err(AuthError::MalformedEnvelope)
    );

    // Flip bit in ciphertext.
    let mut bad_ct = wire.clone();
    bad_ct[OUTER_HEADER_LEN] ^= 0x80;
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &bad_ct, 10),
        Err(AuthError::DecryptionFailed)
    );

    // Flip bit in AEAD tag.
    let mut bad_tag = wire.clone();
    let last = bad_tag.len() - 1;
    bad_tag[last] ^= 0x01;
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &bad_tag, 10),
        Err(AuthError::DecryptionFailed)
    );

    // Truncated envelope.
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &wire[..OUTER_HEADER_LEN + 1], 10),
        Err(AuthError::MalformedEnvelope)
    );
    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            enclosing,
            &wire[..OUTER_HEADER_LEN + AEAD_TAG_LEN - 1],
            10
        ),
        Err(AuthError::MalformedEnvelope)
    );

    // Trailing outer bytes invalidate AEAD tag.
    let mut trailing_outer = wire.clone();
    trailing_outer.push(0);
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &trailing_outer, 10),
        Err(AuthError::DecryptionFailed)
    );

    // Signed inner body with trailing bytes -> MalformedEnvelope.
    let signer = signature::Ed25519KeyPair::from_seed_unchecked(&seed_1).unwrap();
    let mut inner_trailing = build_raw_inner_body(
        "prod",
        1,
        1,
        5,
        3,
        500,
        PAYLOAD_KIND_RECORD,
        Some("worker-1"),
        &[],
    );
    inner_trailing.push(0x42);
    let crafted = seal_custom_inner_body(&dir_key, "prod", 1, 1, 1, &signer, &inner_trailing);
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &crafted, 10),
        Err(AuthError::MalformedEnvelope)
    );

    // Signed inner body with non-canonical primary ("Worker-1") -> MalformedEnvelope.
    let inner_noncanon_primary = build_raw_inner_body(
        "prod",
        1,
        1,
        5,
        3,
        500,
        PAYLOAD_KIND_RECORD,
        Some("Worker-1"),
        &[],
    );
    let crafted =
        seal_custom_inner_body(&dir_key, "prod", 1, 1, 2, &signer, &inner_noncanon_primary);
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &crafted, 10),
        Err(AuthError::MalformedEnvelope)
    );

    // Signed inner body with unsorted aliases (["zeta", "alpha"]) -> MalformedEnvelope.
    let inner_unsorted = build_raw_inner_body(
        "prod",
        1,
        1,
        5,
        3,
        500,
        PAYLOAD_KIND_RECORD,
        Some("worker-1"),
        &["zeta", "alpha"],
    );
    let crafted = seal_custom_inner_body(&dir_key, "prod", 1, 1, 3, &signer, &inner_unsorted);
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &crafted, 10),
        Err(AuthError::MalformedEnvelope)
    );

    // Signed inner body with invalid label ("bad.local") -> InvalidNames.
    let inner_invalid = build_raw_inner_body(
        "prod",
        1,
        1,
        5,
        3,
        500,
        PAYLOAD_KIND_RECORD,
        Some("bad.local"),
        &[],
    );
    let crafted = seal_custom_inner_body(&dir_key, "prod", 1, 1, 4, &signer, &inner_invalid);
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &crafted, 10),
        Err(AuthError::InvalidNames(NameError::EmbeddedDot))
    );

    // Signed inner body with unknown payload kind -> MalformedEnvelope.
    let inner_bad_kind = build_raw_inner_body("prod", 1, 1, 5, 3, 500, 99, None, &[]);
    let crafted = seal_custom_inner_body(&dir_key, "prod", 1, 1, 5, &signer, &inner_bad_kind);
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &crafted, 10),
        Err(AuthError::MalformedEnvelope)
    );

    assert_eq!(index.active_len(), 0);
}

#[test]
fn replay_stale_version_and_withdrawn_replay_rejected() {
    let dir_key = random_non_zero_key();
    let (seed, pub_k) = generate_test_identity();
    let pins = BTreeMap::from([(3, pub_k)]);
    let mut trust = make_trust("prod", 1, 3, seed, dir_key, pins);

    let v1 = trust
        .seal_record(1, 1, 500, &MachineNames::single("node-v1").unwrap())
        .unwrap();
    let v2 = trust
        .seal_record(1, 2, 500, &MachineNames::single("node-v2").unwrap())
        .unwrap();
    let v2_conflict = trust
        .seal_record(1, 2, 500, &MachineNames::single("node-v2-alt").unwrap())
        .unwrap();
    let v3_withdraw = trust.seal_withdrawal(1, 3, 500).unwrap();

    let mut index = NameIndex::new();
    trust
        .verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 3,
                incarnation: 1,
                seq: 2,
            },
            &v2,
            10,
        )
        .unwrap();

    // Older (incarnation, seq) rejected with StaleVersion.
    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 3,
                incarnation: 1,
                seq: 1,
            },
            &v1,
            10,
        ),
        Err(AuthError::StaleVersion)
    );
    assert!(matches!(
        index.lookup("node-v2", 10, |_| true),
        NameLookup::Found(ref rec) if rec.seq == 2
    ));

    // Conflicting names at same (incarnation, seq) rejected with StaleVersion.
    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 3,
                incarnation: 1,
                seq: 2,
            },
            &v2_conflict,
            10,
        ),
        Err(AuthError::StaleVersion)
    );

    // Apply withdrawal at (1, 3).
    trust
        .verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 3,
                incarnation: 1,
                seq: 3,
            },
            &v3_withdraw,
            20,
        )
        .unwrap();
    let withdrawn_snapshot = index.clone();

    // Replaying withdrawal or older record after withdrawal rejected with StaleVersion.
    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 3,
                incarnation: 1,
                seq: 3,
            },
            &v3_withdraw,
            20,
        ),
        Err(AuthError::StaleVersion)
    );
    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 3,
                incarnation: 1,
                seq: 2,
            },
            &v2,
            20,
        ),
        Err(AuthError::StaleVersion)
    );
    assert_eq!(index, withdrawn_snapshot);
}

#[test]
fn enclosing_lsa_mismatch_rejected_without_mutating_index() {
    let dir_key = random_non_zero_key();
    let (seed, pub_k) = generate_test_identity();
    let mut trust = make_trust("prod", 1, 5, seed, dir_key, BTreeMap::from([(5, pub_k)]));

    let wire = trust
        .seal_record(2, 10, 500, &MachineNames::single("worker-5").unwrap())
        .unwrap();
    let mut index = NameIndex::new();

    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 6,
                incarnation: 2,
                seq: 10,
            },
            &wire,
            10,
        ),
        Err(AuthError::EnclosingMismatch)
    );
    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 5,
                incarnation: 99,
                seq: 10,
            },
            &wire,
            10,
        ),
        Err(AuthError::EnclosingMismatch)
    );
    assert_eq!(
        trust.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 5,
                incarnation: 2,
                seq: 11,
            },
            &wire,
            10,
        ),
        Err(AuthError::EnclosingMismatch)
    );
    assert_eq!(index.active_len(), 0);
}

#[test]
fn epoch_change_and_key_rotation_isolate_old_and_new_epochs() {
    let key_epoch_1 = random_non_zero_key();
    let key_epoch_2 = random_non_zero_key();
    let (seed_1, pub_1) = generate_test_identity();
    let (seed_2, pub_2) = generate_test_identity();
    let pins = BTreeMap::from([(1, pub_1), (2, pub_2)]);

    let mut writer_e1 = make_trust("prod", 1, 1, seed_1, key_epoch_1, pins.clone());
    let reader_e1 = make_trust("prod", 1, 2, seed_2, key_epoch_1, pins.clone());
    let mut writer_e2 = make_trust("prod", 2, 1, seed_1, key_epoch_2, pins.clone());
    let reader_e2 = make_trust("prod", 2, 2, seed_2, key_epoch_2, pins);

    let wire_e1 = writer_e1
        .seal_record(1, 1, 500, &MachineNames::single("node-1").unwrap())
        .unwrap();
    let wire_e2 = writer_e2
        .seal_record(1, 2, 500, &MachineNames::single("node-1").unwrap())
        .unwrap();

    let mut index = NameIndex::new();
    // Epoch 1 record rejected by epoch 2 trust.
    assert_eq!(
        reader_e2.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 1,
                incarnation: 1,
                seq: 1,
            },
            &wire_e1,
            10,
        ),
        Err(AuthError::EpochMismatch)
    );

    // Epoch 2 record rejected by old epoch 1 member.
    assert_eq!(
        reader_e1.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 1,
                incarnation: 1,
                seq: 2,
            },
            &wire_e2,
            10,
        ),
        Err(AuthError::EpochMismatch)
    );

    // Even if outer epoch byte were forged to 1, rotated directory_key prevents decryption.
    let mut forged_e2 = wire_e2.clone();
    forged_e2[6..14].copy_from_slice(&1_u64.to_le_bytes());
    assert_eq!(
        reader_e1.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 1,
                incarnation: 1,
                seq: 2,
            },
            &forged_e2,
            10,
        ),
        Err(AuthError::DecryptionFailed)
    );
    assert_eq!(index.active_len(), 0);
}

#[test]
fn expired_claim_rejected_without_mutating_index() {
    let dir_key = random_non_zero_key();
    let (seed, pub_k) = generate_test_identity();
    let mut trust = make_trust("prod", 1, 1, seed, dir_key, BTreeMap::from([(1, pub_k)]));

    let wire = trust
        .seal_record(1, 1, 100, &MachineNames::single("worker-1").unwrap())
        .unwrap();
    let enclosing = EnclosingLsa {
        origin: 1,
        incarnation: 1,
        seq: 1,
    };
    let mut index = NameIndex::new();

    // Boundary expires_at == now is expired.
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &wire, 100),
        Err(AuthError::Expired)
    );
    assert_eq!(
        trust.verify_and_apply(&mut index, enclosing, &wire, 101),
        Err(AuthError::Expired)
    );
    assert_eq!(index.active_len(), 0);
    assert_eq!(index.latest_version(1), None);
}

#[test]
fn session_restart_rotates_salt_and_nonce_increments_monotonically() {
    let dir_key = random_non_zero_key();
    let (seed, pub_k) = generate_test_identity();
    let pins = BTreeMap::from([(1, pub_k)]);
    let names = MachineNames::new("worker-1", &["alpha"]).unwrap();

    let mut session_a = make_trust("prod", 1, 1, seed, dir_key, pins.clone());
    let mut session_b = make_trust("prod", 1, 1, seed, dir_key, pins);

    assert_ne!(session_a.session_salt, session_b.session_salt);
    assert_eq!(session_a.next_nonce, 1);

    let wire_a1 = session_a.seal_record(1, 1, 500, &names).unwrap();
    assert_eq!(session_a.next_nonce, 2);
    let wire_a2 = session_a.seal_record(1, 1, 500, &names).unwrap();
    assert_eq!(session_a.next_nonce, 3);
    let wire_b1 = session_b.seal_record(1, 1, 500, &names).unwrap();

    // Nonce sequence encoded in outer header [30..38] advances strictly.
    assert_eq!(u64::from_le_bytes(wire_a1[30..38].try_into().unwrap()), 1);
    assert_eq!(u64::from_le_bytes(wire_a2[30..38].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(wire_b1[30..38].try_into().unwrap()), 1);

    // Distinct ciphertexts across nonces and across restarted sessions.
    assert_ne!(wire_a1, wire_a2);
    assert_ne!(wire_a1, wire_b1);

    // Nonce exhaustion fails closed without wrapping.
    session_a.next_nonce = u64::MAX;
    assert_eq!(
        session_a.seal_record(1, 2, 500, &names),
        Err(AuthError::NonceExhausted)
    );
    assert_eq!(
        session_a.seal_withdrawal(1, 3, 500),
        Err(AuthError::NonceExhausted)
    );
    assert_eq!(session_a.next_nonce, u64::MAX);
}

#[test]
fn revoking_origin_rejects_future_claims_without_mutating_index() {
    let dir_key = random_non_zero_key();
    let (seed_1, pub_1) = generate_test_identity();
    let (seed_2, pub_2) = generate_test_identity();
    let pins = BTreeMap::from([(1, pub_1), (2, pub_2)]);

    let mut writer_1 = make_trust("prod", 1, 1, seed_1, dir_key, pins.clone());
    let mut verifier = make_trust("prod", 1, 2, seed_2, dir_key, pins);

    let wire_1 = writer_1
        .seal_record(1, 1, 500, &MachineNames::single("worker-1").unwrap())
        .unwrap();
    let wire_2 = writer_1
        .seal_record(1, 2, 600, &MachineNames::single("worker-1-new").unwrap())
        .unwrap();

    let mut index = NameIndex::new();
    verifier
        .verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 1,
                incarnation: 1,
                seq: 1,
            },
            &wire_1,
            10,
        )
        .unwrap();
    let before_revoke = index.clone();

    assert!(verifier.revoke_origin(1));
    assert!(!verifier.revoke_origin(1));
    assert!(!verifier.has_pin(1));

    // Existing index state untouched by revocation, and future claim rejected as UnknownOrigin.
    assert_eq!(index, before_revoke);
    assert_eq!(
        verifier.verify_and_apply(
            &mut index,
            EnclosingLsa {
                origin: 1,
                incarnation: 1,
                seq: 2,
            },
            &wire_2,
            20,
        ),
        Err(AuthError::UnknownOrigin)
    );
    assert_eq!(index, before_revoke);
}

#[test]
fn size_bound_4096_enforced() {
    let dir_key = random_non_zero_key();
    let (seed, pub_k) = generate_test_identity();
    let trust = make_trust("prod", 1, 1, seed, dir_key, BTreeMap::from([(1, pub_k)]));

    let oversized = vec![0u8; MAX_LSA_NAMES_RECORD + 1];
    assert_eq!(
        trust.open(
            EnclosingLsa {
                origin: 1,
                incarnation: 1,
                seq: 1,
            },
            &oversized,
            10,
        ),
        Err(AuthError::RecordTooLarge)
    );

    let exact_limit_garbage = vec![0u8; MAX_LSA_NAMES_RECORD];
    assert_eq!(
        trust.open(
            EnclosingLsa {
                origin: 1,
                incarnation: 1,
                seq: 1,
            },
            &exact_limit_garbage,
            10,
        ),
        Err(AuthError::MalformedEnvelope)
    );
}
