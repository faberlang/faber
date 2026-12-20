//! Unit tests for per-module transport reuse contract (F1, #338).

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::ir_cache::{
    ArtifactTier, EntryMetadata, GenerationManifest, GenerationStore, HirInitMode, LogicalModuleId,
    ModuleArtifactRecord, PackageInstanceId, PayloadDigest, PayloadEncoding, PersistedModuleEntry,
    PersistedProviderBinding, ProviderCarriageMode, Sha256Hex, TierPolicy, TierProfile,
};

fn sample_key(source_path: &str, relative_path: &str) -> TransportReuseKey {
    let mut omitted = BTreeSet::new();
    omitted.insert("./leaf".to_owned());
    let mut local_edges = BTreeMap::new();
    local_edges.insert("core_leaf".to_owned(), "src/core/leaf.fab".to_owned());
    TransportReuseKey {
        schema_version: TRANSPORT_REUSE_SCHEMA_VERSION,
        encoding: PayloadEncoding::Text,
        tier: ArtifactTier::Hir,
        hir_schema_version: 161,
        wire_shape_hash: 0x1234_5678_9abc_def0,
        host_float_widen: false,
        init_mode: HirInitMode::Eager,
        supports_rational: false,
        policy_digest: Sha256Hex::of_bytes(b"policy-v1"),
        carriage_mode: ProviderCarriageMode::OmitCarried,
        omitted_providers: omitted,
        source_path: source_path.to_owned(),
        relative_path: relative_path.to_owned(),
        local_edges,
        external_providers: vec![PersistedProviderBinding {
            binding: "ext_badge".to_owned(),
            selective: false,
            provider: "extlib".to_owned(),
            module: vec!["badge".to_owned()],
            visibility: "private".to_owned(),
        }],
        own_unit_digest: Sha256Hex::of_bytes(b"own-unit-v1"),
        retained_provider_closure_digest: Sha256Hex::of_bytes(b"closure-v1"),
    }
}

fn sample_entry(key: &TransportReuseKey, bytes: &[u8]) -> PersistedModuleEntry {
    let pkg = PackageInstanceId::new("demo", "0.1.0", "root").unwrap();
    let module = LogicalModuleId::new(pkg, &key.source_path).unwrap();
    let digest = PayloadDigest::compute(bytes, key.encoding);
    let profile = TierProfile {
        schema_version: key.hir_schema_version,
        provider_carriage: key.carriage_mode,
        policy: TierPolicy::Hir {
            host_float_widen: key.host_float_widen,
            init_mode: key.init_mode,
        },
    };
    let artifact = ModuleArtifactRecord {
        module,
        display_name: Some("module-0.fab".to_owned()),
        tier: ArtifactTier::Hir,
        profile,
        derivation_key: super::super::DerivationKey::parse(
            "test.derivation",
            Sha256Hex::of_bytes(b"deriv").as_str(),
        )
        .unwrap(),
        payload_digest: digest.clone(),
        metadata_digest: None,
    };
    PersistedModuleEntry {
        source: key.source_path.clone(),
        segments: vec!["util".to_owned()],
        document: "module-0.fab".to_owned(),
        payload_digest: digest,
        artifact,
        providers: key.external_providers.clone(),
        transport_reuse: Some(TransportReuseEvidence::build(key.clone()).unwrap()),
        frontend_skip: None,
        comptime_reads: None,
    }
}

#[test]
fn matching_key_is_hit_and_returns_exact_digest() {
    let key = sample_key("src/alt/util.fab", "util.fab");
    let bytes = b"+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(ok)\n";
    let entry = sample_entry(&key, bytes);
    let verdict = evaluate_module_transport_reuse(true, Some(&entry), &key);
    assert_eq!(
        verdict,
        TransportReuseVerdict::Hit {
            digest: PayloadDigest::compute(bytes, PayloadEncoding::Text),
        }
    );
}

#[test]
fn every_key_axis_invalidates_independently() {
    let base = sample_key("src/alt/util.fab", "util.fab");
    let entry = sample_entry(&base, b"payload");

    let cases: Vec<(
        &str,
        Box<dyn FnOnce(&mut TransportReuseKey)>,
        TransportReuseMissReason,
    )> = vec![
        (
            "encoding",
            Box::new(|k| k.encoding = PayloadEncoding::CompactText),
            TransportReuseMissReason::EncodingMismatch {
                cached: PayloadEncoding::Text,
                live: PayloadEncoding::CompactText,
            },
        ),
        (
            "hir_schema_version",
            Box::new(|k| k.hir_schema_version += 1),
            TransportReuseMissReason::HirSchemaVersionMismatch {
                cached: 161,
                live: 162,
            },
        ),
        (
            "wire_shape_hash",
            Box::new(|k| k.wire_shape_hash ^= 1),
            TransportReuseMissReason::WireShapeMismatch {
                cached: 0x1234_5678_9abc_def0,
                live: 0x1234_5678_9abc_def1,
            },
        ),
        (
            "host_float_widen",
            Box::new(|k| k.host_float_widen = true),
            TransportReuseMissReason::WideningMismatch {
                cached: false,
                live: true,
            },
        ),
        (
            "init_mode",
            Box::new(|k| k.init_mode = HirInitMode::KeepAuthoredConstants),
            TransportReuseMissReason::InitModeMismatch {
                cached: HirInitMode::Eager,
                live: HirInitMode::KeepAuthoredConstants,
            },
        ),
        (
            "supports_rational",
            Box::new(|k| k.supports_rational = true),
            TransportReuseMissReason::RationalCapabilityMismatch {
                cached: false,
                live: true,
            },
        ),
        (
            "policy_digest",
            Box::new(|k| k.policy_digest = Sha256Hex::of_bytes(b"policy-v2")),
            TransportReuseMissReason::PolicyDigestMismatch,
        ),
        (
            "carriage_mode",
            Box::new(|k| {
                k.carriage_mode = ProviderCarriageMode::IncludeCarried;
                k.omitted_providers.clear();
            }),
            TransportReuseMissReason::CarriageModeMismatch {
                cached: ProviderCarriageMode::OmitCarried,
                live: ProviderCarriageMode::IncludeCarried,
            },
        ),
        (
            "omitted_providers",
            Box::new(|k| {
                k.omitted_providers.insert("./extra".to_owned());
            }),
            TransportReuseMissReason::OmissionSetMismatch,
        ),
        (
            "source_path",
            Box::new(|k| k.source_path = "src/core/util.fab".to_owned()),
            TransportReuseMissReason::SourceIdentityMismatch,
        ),
        (
            "local_edges",
            Box::new(|k| {
                k.local_edges
                    .insert("renamed_leaf".to_owned(), "src/core/leaf.fab".to_owned());
            }),
            TransportReuseMissReason::LocalEdgesMismatch,
        ),
        (
            "external_providers",
            Box::new(|k| k.external_providers[0].visibility = "public".to_owned()),
            TransportReuseMissReason::ExternalProvidersMismatch,
        ),
        (
            "own_unit_digest",
            Box::new(|k| k.own_unit_digest = Sha256Hex::of_bytes(b"own-unit-v2")),
            TransportReuseMissReason::OwnUnitDigestMismatch,
        ),
        (
            "retained_provider_closure",
            Box::new(|k| {
                k.retained_provider_closure_digest = Sha256Hex::of_bytes(b"extlib-badge-7002");
            }),
            TransportReuseMissReason::RetainedProviderClosureMismatch,
        ),
    ];

    for (label, mutate, expected_reason) in cases {
        let mut live = base.clone();
        mutate(&mut live);
        match evaluate_module_transport_reuse(true, Some(&entry), &live) {
            TransportReuseVerdict::Hit { .. } => {
                panic!("expected miss when `{label}` changed");
            }
            TransportReuseVerdict::Miss { reasons } => {
                assert!(
                    reasons.contains(&expected_reason),
                    "case `{label}`: expected `{expected_reason:?}` in `{reasons:?}`"
                );
            }
        }
    }
}

#[test]
fn warning_missing_and_tampered_evidence_fail_closed() {
    let key = sample_key("src/alt/util.fab", "util.fab");
    let entry = sample_entry(&key, b"payload");

    assert_eq!(
        evaluate_module_transport_reuse(false, Some(&entry), &key),
        TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::WarningBearingBuild],
        }
    );
    assert_eq!(
        evaluate_module_transport_reuse(true, None, &key),
        TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::NoCachedEntry],
        }
    );

    let mut no_evidence = entry.clone();
    no_evidence.transport_reuse = None;
    assert_eq!(
        evaluate_module_transport_reuse(true, Some(&no_evidence), &key),
        TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::MissingEvidence],
        }
    );

    let mut tampered = entry.clone();
    let bad_digest = Sha256Hex::of_bytes(b"tampered");
    tampered.transport_reuse.as_mut().unwrap().key_digest = bad_digest.clone();
    match evaluate_module_transport_reuse(true, Some(&tampered), &key) {
        TransportReuseVerdict::Miss { reasons } => {
            assert!(matches!(
                reasons.as_slice(),
                [TransportReuseMissReason::EvidenceDigestMismatch { found, .. }]
                if found == &bad_digest
            ));
        }
        TransportReuseVerdict::Hit { .. } => panic!("tampered evidence must miss"),
    }

    let mut bad_encoding = entry;
    bad_encoding.payload_digest.encoding = PayloadEncoding::CompactText;
    assert_eq!(
        evaluate_module_transport_reuse(true, Some(&bad_encoding), &key),
        TransportReuseVerdict::Miss {
            reasons: vec![TransportReuseMissReason::PayloadEncodingMismatch {
                cached: PayloadEncoding::CompactText,
                live: PayloadEncoding::Text,
            }],
        }
    );

    let mut bad_full = sample_key("src/alt/util.fab", "util.fab");
    bad_full.carriage_mode = ProviderCarriageMode::IncludeCarried;
    assert!(bad_full.validate().is_err());

    let mut bad_tier = sample_key("src/alt/util.fab", "util.fab");
    bad_tier.tier = ArtifactTier::Mir;
    assert!(bad_tier.validate().is_err());
}

#[test]
fn external_provider_order_does_not_affect_key_digest() {
    let mut a = sample_key("src/main.fab", "main.fab");
    let mut b = a.clone();
    let second = PersistedProviderBinding {
        binding: "console".to_owned(),
        selective: false,
        provider: "norma".to_owned(),
        module: vec!["console".to_owned()],
        visibility: "private".to_owned(),
    };
    a.external_providers.push(second.clone());
    b.external_providers.insert(0, second);
    assert_eq!(a.compute_digest(), b.compute_digest());
    let entry = sample_entry(&a, b"main");
    assert!(matches!(
        evaluate_module_transport_reuse(true, Some(&entry), &b),
        TransportReuseVerdict::Hit { .. }
    ));
}

#[test]
fn m8_reduced_vs_full_carriage_invalidation_matrix() {
    // Exact m8 (2:2:16) dependency graph:
    // 4 modules embed extlib:badge: alt/util, branch_0/node, branch_1/node, main.
    // All 8 modules are transitively reachable from leaf.fab.
    let modules = [
        ("src/core/leaf.fab", false, false),
        ("src/core/util.fab", true, false),
        ("src/alt/util.fab", true, true),
        ("src/mid/branch_0/helper.fab", true, false),
        ("src/mid/branch_0/node.fab", true, true),
        ("src/mid/branch_1/helper.fab", true, false),
        ("src/mid/branch_1/node.fab", true, true),
        ("src/main.fab", true, true),
    ];

    let build_keys = |carriage: ProviderCarriageMode, leaf_rev: &str, badge_rev: &str| {
        modules
            .iter()
            .map(|&(src, depends_on_leaf, embeds_badge)| {
                let mut key = sample_key(src, src.rsplit('/').next().unwrap());
                key.carriage_mode = carriage;
                key.omitted_providers =
                    if carriage == ProviderCarriageMode::OmitCarried && depends_on_leaf {
                        BTreeSet::from(["leaf".to_owned()])
                    } else {
                        BTreeSet::new()
                    };
                key.own_unit_digest = Sha256Hex::of_bytes(
                    if src == "src/core/leaf.fab" {
                        format!("{src}:{leaf_rev}")
                    } else {
                        src.to_owned()
                    }
                    .as_bytes(),
                );
                let mut closure_parts = Vec::new();
                if embeds_badge {
                    closure_parts.push(format!("extlib:badge:{badge_rev}"));
                }
                if carriage == ProviderCarriageMode::IncludeCarried && depends_on_leaf {
                    closure_parts.push(format!("local:leaf:{leaf_rev}"));
                }
                key.retained_provider_closure_digest =
                    Sha256Hex::of_bytes(closure_parts.join("|").as_bytes());
                (src.to_owned(), key)
            })
            .collect::<BTreeMap<_, _>>()
    };

    let count_misses = |baseline: &BTreeMap<String, TransportReuseKey>,
                        live: &BTreeMap<String, TransportReuseKey>| {
        let mut misses = Vec::new();
        for (src, live_key) in live {
            let entry = sample_entry(&baseline[src], b"doc");
            if matches!(
                evaluate_module_transport_reuse(true, Some(&entry), live_key),
                TransportReuseVerdict::Miss { .. }
            ) {
                misses.push(src.clone());
            }
        }
        misses
    };

    // Reduced carriage
    let red_base = build_keys(ProviderCarriageMode::OmitCarried, "13", "7001");
    assert_eq!(count_misses(&red_base, &red_base).len(), 0);
    assert_eq!(
        count_misses(
            &red_base,
            &build_keys(ProviderCarriageMode::OmitCarried, "14", "7001")
        ),
        vec!["src/core/leaf.fab".to_owned()]
    );
    assert_eq!(
        count_misses(
            &red_base,
            &build_keys(ProviderCarriageMode::OmitCarried, "13", "7002")
        ),
        vec![
            "src/alt/util.fab".to_owned(),
            "src/main.fab".to_owned(),
            "src/mid/branch_0/node.fab".to_owned(),
            "src/mid/branch_1/node.fab".to_owned(),
        ]
    );

    // Full carriage: leaf edit invalidates all 8 modules carrying leaf transitively!
    let full_base = build_keys(ProviderCarriageMode::IncludeCarried, "13", "7001");
    assert_eq!(
        count_misses(
            &full_base,
            &build_keys(ProviderCarriageMode::IncludeCarried, "14", "7001")
        )
        .len(),
        8
    );

    // Mode switch: reduced -> full misses all 8 modules.
    assert_eq!(count_misses(&red_base, &full_base).len(), 8);
}

#[test]
fn read_reusable_module_blob_checks_membership_integrity_and_wasm_magic() {
    let dir = tempfile::tempdir().unwrap();
    let store = GenerationStore::new(dir.path().join("cache"));
    let pkg = PackageInstanceId::new("demo", "0.1.0", "root").unwrap();
    let module = LogicalModuleId::new(pkg.clone(), "src/main.fab").unwrap();
    let good_bytes = b"+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(ok)\n";
    let wasm_bytes = b"\0asm\x01\x00\x00\x00";
    let good_digest = PayloadDigest::compute(good_bytes, PayloadEncoding::Text);
    let wasm_digest = PayloadDigest::compute(wasm_bytes, PayloadEncoding::Text);

    store.publish_blob(&good_digest, good_bytes).unwrap();
    store.publish_blob(&wasm_digest, wasm_bytes).unwrap();

    let deriv =
        super::super::DerivationKey::parse("test.deriv", Sha256Hex::of_bytes(b"d").as_str())
            .unwrap();
    let profile = TierProfile {
        schema_version: 161,
        provider_carriage: ProviderCarriageMode::OmitCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    };
    let good_artifact = ModuleArtifactRecord {
        module: module.clone(),
        display_name: Some("module-0.fab".to_owned()),
        tier: ArtifactTier::Hir,
        profile: profile.clone(),
        derivation_key: deriv.clone(),
        payload_digest: good_digest.clone(),
        metadata_digest: None,
    };
    let wasm_artifact = ModuleArtifactRecord {
        module: LogicalModuleId::new(pkg.clone(), "src/bad.fab").unwrap(),
        display_name: Some("module-1.fab".to_owned()),
        tier: ArtifactTier::Hir,
        profile: profile.clone(),
        derivation_key: deriv.clone(),
        payload_digest: wasm_digest,
        metadata_digest: None,
    };
    let foreign_artifact = ModuleArtifactRecord {
        module: LogicalModuleId::new(pkg.clone(), "src/foreign.fab").unwrap(),
        display_name: Some("module-2.fab".to_owned()),
        tier: ArtifactTier::Hir,
        profile,
        derivation_key: deriv,
        payload_digest: good_digest.clone(),
        metadata_digest: None,
    };

    let manifest = GenerationManifest::build(
        pkg,
        EntryMetadata {
            entry_module: Some(module),
            edition: "balbus".to_owned(),
            package_kind: Some("bin".to_owned()),
        },
        Sha256Hex::of_bytes(b"inputs"),
        vec![good_artifact.clone(), wasm_artifact.clone()],
        Vec::new(),
    )
    .unwrap();
    store.commit_generation(&manifest).unwrap();
    let pinned = store.open_pinned_generation().unwrap().unwrap();

    assert_eq!(
        read_reusable_module_blob(&pinned, &good_artifact, "src/main.fab").unwrap(),
        good_bytes
    );
    assert!(matches!(
        read_reusable_module_blob(&pinned, &wasm_artifact, "src/bad.fab"),
        Err(TransportReuseMissReason::ForbiddenPayload { .. })
    ));
    assert!(matches!(
        read_reusable_module_blob(&pinned, &foreign_artifact, "src/foreign.fab"),
        Err(TransportReuseMissReason::ArtifactNotInGeneration { .. })
    ));

    // Corrupt the good blob on disk and verify read fails closed.
    let blob_path = store.blobs().blob_path(&good_digest.sha256).unwrap();
    std::fs::write(&blob_path, b"corrupted").unwrap();
    assert!(matches!(
        read_reusable_module_blob(&pinned, &good_artifact, "src/main.fab"),
        Err(TransportReuseMissReason::BlobVerificationFailed { .. })
    ));
}

#[test]
fn persisted_module_entry_omits_absent_evidence_and_round_trips_present_evidence() {
    let bytes_a = b"+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n(a)\n";
    let key_a = sample_key("src/a.fab", "a.fab");
    let evidence_a = TransportReuseEvidence::build(key_a.clone()).unwrap();

    let entry_a = sample_entry(&key_a, bytes_a);
    let json_a = serde_json::to_string(&entry_a).unwrap();
    let decoded_a: PersistedModuleEntry = serde_json::from_str(&json_a).unwrap();
    assert_eq!(decoded_a.transport_reuse, Some(evidence_a));

    let mut entry_none = entry_a;
    entry_none.transport_reuse = None;
    let json_none = serde_json::to_string(&entry_none).unwrap();
    assert!(!json_none.contains("transport_reuse"));
    let decoded_none: PersistedModuleEntry = serde_json::from_str(&json_none).unwrap();
    assert_eq!(decoded_none.transport_reuse, None);
}

#[test]
fn verified_digest_returns_digest_only_when_valid_and_unmodified() {
    let key = sample_key("src/a.fab", "a.fab");
    let evidence = TransportReuseEvidence::build(key.clone()).unwrap();
    assert_eq!(evidence.verified_digest(), Some(&evidence.key_digest));
    assert_eq!(evidence.key_digest, key.compute_digest());

    let mut tampered_digest = evidence.clone();
    tampered_digest.key_digest = Sha256Hex::of_bytes(b"tampered");
    assert_eq!(tampered_digest.verified_digest(), None);

    let mut invalid_key = evidence;
    invalid_key.key.schema_version = TRANSPORT_REUSE_SCHEMA_VERSION + 1;
    assert_eq!(invalid_key.verified_digest(), None);
}
