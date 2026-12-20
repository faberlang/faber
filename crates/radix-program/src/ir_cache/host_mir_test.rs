//! Unit tests for the plain-host local MIR cache contract and fail-closed revalidation.

use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::ir_cache::{
    BlobMissReason, CacheControlMode, GenerationStore, PackageInstanceId, StorageBudget,
    StoreFaultPolicy,
};

fn sample_module() -> LogicalModuleId {
    let pkg = PackageInstanceId::new("local_app", "0.1.0", "root").expect("package id");
    LogicalModuleId::new(pkg, "src/helper.fab").expect("module id")
}

fn sample_inputs() -> HostMirCacheKeyInputs {
    HostMirCacheKeyInputs {
        cache_schema_version: HOST_MIR_CACHE_SCHEMA_VERSION,
        module: sample_module(),
        source_digest: Sha256Hex::of_bytes(b"source-v1"),
        validated_hir_digest: Sha256Hex::of_bytes(b"hir-v1"),
        imported_nominal_layouts_digest: Sha256Hex::of_bytes(b"layouts-v1"),
        imported_interface_digests: BTreeMap::from([(
            "dep".to_owned(),
            Sha256Hex::of_bytes(b"iface-dep-v1"),
        )]),
        resolved_imports: BTreeMap::from([(
            "dep".to_owned(),
            HostMirResolvedImport {
                binding: "dep".to_owned(),
                target_identity: "local:src/dep.fab".to_owned(),
                interface_digest: Sha256Hex::of_bytes(b"iface-dep-v1"),
                synthetic_remap_digest: Some(Sha256Hex::of_bytes(b"remap-v1")),
            },
        )]),
        producer_version: "1.40.0".to_owned(),
        producer_build_identity: Some("commit-deadbeef".to_owned()),
        edition: "balbus".to_owned(),
        policy: HostMirLoweringPolicy::plain_host(true, false),
    }
}

fn sample_payload() -> Vec<u8> {
    b"(mir (schema 4) (program ()) (types ()) (layouts ()) (metadata ()) (symbols ()))\n".to_vec()
}

fn simple_validator(bytes: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|err| format!("invalid utf8: {err}"))?;
    if !text.starts_with("(mir (schema 4)") {
        return Err("schema mismatch or invalid envelope".to_owned());
    }
    if !text.trim_end().ends_with(')') {
        return Err("truncated MIR payload".to_owned());
    }
    Ok(())
}

fn open_cache(root: &std::path::Path, mode: CacheControlMode) -> HostMirCache {
    let store = GenerationStore::new(root);
    let managed = ManagedCache::new(
        store,
        mode,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    HostMirCache::new(managed)
}

#[test]
fn host_mir_key_changes_independently_for_every_input_policy_import_and_profile_field() {
    let base_inputs = sample_inputs();
    let base = HostMirCacheKey::derive(&base_inputs).expect("base key");

    // Portable MIR freshness stamp is bound and aligned with radix_module's helper.
    let expected_stamp = radix_module::driver::portable_mir_freshness_stamp(
        base_inputs.source_digest.as_str(),
        &[
            format!(
                "dep={}",
                base_inputs.imported_interface_digests["dep"].as_str()
            ),
            format!(
                "__nominal_layouts__={}",
                base_inputs.imported_nominal_layouts_digest.as_str()
            ),
        ],
        &base_inputs.policy.to_portable_policy(),
    );
    assert_eq!(base.portable_mir_stamp(), expected_stamp);

    // Map insertion order does not affect derived key.
    let mut order_a = base_inputs.clone();
    order_a.imported_interface_digests = BTreeMap::from([
        ("z".to_owned(), Sha256Hex::of_bytes(b"2")),
        ("a".to_owned(), Sha256Hex::of_bytes(b"1")),
    ]);
    let mut order_b = base_inputs.clone();
    order_b.imported_interface_digests = BTreeMap::from([
        ("a".to_owned(), Sha256Hex::of_bytes(b"1")),
        ("z".to_owned(), Sha256Hex::of_bytes(b"2")),
    ]);
    assert_eq!(
        HostMirCacheKey::derive(&order_a).expect("order a"),
        HostMirCacheKey::derive(&order_b).expect("order b")
    );

    let mut cases: Vec<(&str, HostMirCacheKeyInputs)> = Vec::new();

    let mut source = base_inputs.clone();
    source.source_digest = Sha256Hex::of_bytes(b"source-v2");
    cases.push(("source_digest", source));

    let mut hir = base_inputs.clone();
    hir.validated_hir_digest = Sha256Hex::of_bytes(b"hir-v2");
    cases.push(("validated_hir_digest", hir));

    let mut layouts = base_inputs.clone();
    layouts.imported_nominal_layouts_digest = Sha256Hex::of_bytes(b"layouts-v2");
    cases.push(("imported_nominal_layouts_digest", layouts));

    let mut iface = base_inputs.clone();
    iface
        .imported_interface_digests
        .insert("dep".to_owned(), Sha256Hex::of_bytes(b"iface-dep-v2"));
    cases.push(("imported_interface_digests", iface));

    let mut resolved_target = base_inputs.clone();
    if let Some(entry) = resolved_target.resolved_imports.get_mut("dep") {
        entry.target_identity = "local:src/other_dep.fab".to_owned();
    }
    cases.push(("resolved_imports.target_identity", resolved_target));

    let mut resolved_remap = base_inputs.clone();
    if let Some(entry) = resolved_remap.resolved_imports.get_mut("dep") {
        entry.synthetic_remap_digest = Some(Sha256Hex::of_bytes(b"remap-v2"));
    }
    cases.push(("resolved_imports.synthetic_remap_digest", resolved_remap));

    let mut guard = base_inputs.clone();
    guard.policy.omit_mir_edge_guard = true;
    cases.push(("policy.omit_mir_edge_guard", guard));

    let mut helpers = base_inputs.clone();
    helpers.policy.infer_kernel_helpers = false;
    cases.push(("policy.infer_kernel_helpers", helpers));

    let mut air_host = base_inputs.clone();
    air_host.policy.air_lanes_as_host = true;
    cases.push(("policy.air_lanes_as_host", air_host));

    let mut no_fuse = base_inputs.clone();
    no_fuse.policy.no_fuse = true;
    cases.push(("policy.no_fuse", no_fuse));

    let mut profile = base_inputs.clone();
    profile.policy.profile_id = "plain-host-alt".to_owned();
    cases.push(("policy.profile_id", profile));

    let mut extra = base_inputs.clone();
    extra
        .policy
        .extra_switches
        .insert("opt".to_owned(), "fast".to_owned());
    cases.push(("policy.extra_switches", extra));

    let mut producer = base_inputs.clone();
    producer.producer_version = "1.41.0".to_owned();
    cases.push(("producer_version", producer));

    let mut build_id = base_inputs.clone();
    build_id.producer_build_identity = Some("commit-cafebabe".to_owned());
    cases.push(("producer_build_identity", build_id));

    let mut edition = base_inputs;
    edition.edition = "other".to_owned();
    cases.push(("edition", edition));

    for (label, mutated) in cases {
        let derived = HostMirCacheKey::derive(&mutated).expect("valid mutated key");
        assert_ne!(
            derived.digest(),
            base.digest(),
            "mutating `{label}` must change the host MIR cache key digest"
        );
    }
}

#[test]
fn host_mir_key_rejects_wrong_schema_device_policy_and_unknown_build_identity() {
    let mut wrong_schema = sample_inputs();
    wrong_schema.policy.mir_schema_version = 3;
    assert_eq!(
        HostMirCacheKey::derive(&wrong_schema),
        Err(HostMirCacheKeyError::UnsupportedMirSchema {
            found: 3,
            expected: HOST_MIR_WIRE_SCHEMA_VERSION,
        })
    );

    let mut future_schema = sample_inputs();
    future_schema.policy.mir_schema_version = 5;
    assert_eq!(
        HostMirCacheKey::derive(&future_schema),
        Err(HostMirCacheKeyError::UnsupportedMirSchema {
            found: 5,
            expected: HOST_MIR_WIRE_SCHEMA_VERSION,
        })
    );

    let mut device = sample_inputs();
    device.policy.device_kernels = true;
    assert!(matches!(
        HostMirCacheKey::derive(&device),
        Err(HostMirCacheKeyError::NonPlainHostPolicy { .. })
    ));

    for bad_build in [None, Some(String::new()), Some("unknown".to_owned())] {
        let mut inputs = sample_inputs();
        inputs.producer_build_identity = bad_build;
        assert_eq!(
            HostMirCacheKey::derive(&inputs),
            Err(HostMirCacheKeyError::UnknownProducerBuildIdentity)
        );
    }

    let mut wrong_cache_schema = sample_inputs();
    wrong_cache_schema.cache_schema_version = 99;
    assert_eq!(
        HostMirCacheKey::derive(&wrong_cache_schema),
        Err(HostMirCacheKeyError::UnsupportedCacheSchema {
            found: 99,
            expected: HOST_MIR_CACHE_SCHEMA_VERSION,
        })
    );

    #[cfg(feature = "package-mir")]
    assert_eq!(
        HOST_MIR_WIRE_SCHEMA_VERSION,
        radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION
    );
}

#[test]
fn host_mir_cache_hits_on_repeat_and_misses_on_guard_layout_and_source_mutations() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = open_cache(dir.path(), CacheControlMode::Enabled);
    let base = sample_inputs();
    let payload = sample_payload();
    let calls = AtomicUsize::new(0);

    let first = cache
        .lookup_or_compute(&base, PayloadEncoding::Text, simple_validator, || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(payload.clone())
        })
        .expect("cold compute");
    assert!(!first.is_hit());
    assert_eq!(first.miss_reason(), Some(&HostMirMissReason::NoGeneration));
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let second = cache
        .lookup_or_compute(&base, PayloadEncoding::Text, simple_validator, || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(b"(mir (schema 4) (program (unexpected)))\n".to_vec())
        })
        .expect("warm hit");
    assert!(second.is_hit());
    assert_eq!(second.bytes(), payload.as_slice());
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Mutate guard policy -> separate TierProfile slot -> EntryNotFound miss.
    let mut omit_guard = base.clone();
    omit_guard.policy.omit_mir_edge_guard = true;
    assert_eq!(
        cache
            .lookup(&omit_guard, simple_validator)
            .expect("guard lookup"),
        HostMirLookupOutcome::Miss(HostMirMissReason::EntryNotFound)
    );

    // Mutate imported nominal layout on same profile -> KeyMismatch miss.
    let mut layout_changed = base.clone();
    layout_changed.imported_nominal_layouts_digest = Sha256Hex::of_bytes(b"layouts-reordered");
    assert!(matches!(
        cache
            .lookup(&layout_changed, simple_validator)
            .expect("layout lookup"),
        HostMirLookupOutcome::Miss(HostMirMissReason::KeyMismatch { .. })
    ));

    // Mutate source body on same profile -> KeyMismatch miss.
    let mut source_changed = base;
    source_changed.source_digest = Sha256Hex::of_bytes(b"source-v2");
    assert!(matches!(
        cache
            .lookup(&source_changed, simple_validator)
            .expect("source lookup"),
        HostMirLookupOutcome::Miss(HostMirMissReason::KeyMismatch { .. })
    ));
}

#[test]
fn host_mir_cache_rejects_corrupt_truncated_and_ineligible_units_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = open_cache(dir.path(), CacheControlMode::Enabled);
    let inputs = sample_inputs();
    let fresh = sample_payload();

    // Ineligible unit skips cache read and write entirely.
    let ineligible_calls = AtomicUsize::new(0);
    let ineligible = cache
        .lookup_or_compute_eligible(
            HostMirEligibility::Ineligible(HostMirIneligibilityReason::HasGenericDeclaration),
            &inputs,
            PayloadEncoding::Text,
            simple_validator,
            || {
                ineligible_calls.fetch_add(1, Ordering::Relaxed);
                Ok(fresh.clone())
            },
        )
        .expect("ineligible compute");
    assert!(!ineligible.is_hit());
    assert_eq!(ineligible_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        ineligible.miss_reason(),
        Some(&HostMirMissReason::Ineligible(
            HostMirIneligibilityReason::HasGenericDeclaration
        ))
    );
    assert_eq!(
        cache
            .lookup(&inputs, simple_validator)
            .expect("not persisted"),
        HostMirLookupOutcome::Miss(HostMirMissReason::NoGeneration)
    );

    // Seed a valid blob, then corrupt it on disk.
    let published = cache
        .publish(&inputs, &fresh, PayloadEncoding::Text, simple_validator)
        .expect("publish");
    let HostMirPublishOutcome::Published { payload_digest, .. } = published else {
        panic!("expected published outcome");
    };
    let blob_path = cache
        .managed_cache()
        .store()
        .blobs()
        .blob_path(&payload_digest.sha256)
        .expect("blob path");
    fs::write(&blob_path, b"(mir (schema 4) (truncated").expect("corrupt blob");

    let lookup = cache
        .lookup(&inputs, simple_validator)
        .expect("lookup corrupt");
    assert!(matches!(
        lookup,
        HostMirLookupOutcome::Miss(HostMirMissReason::InvalidBlob {
            reason: BlobMissReason::DigestMismatch { .. } | BlobMissReason::LengthMismatch { .. }
        })
    ));

    // Recompute fallback replaces the corrupt entry cleanly.
    let recompute_calls = AtomicUsize::new(0);
    let recovered = cache
        .lookup_or_compute(&inputs, PayloadEncoding::Text, simple_validator, || {
            recompute_calls.fetch_add(1, Ordering::Relaxed);
            Ok(fresh.clone())
        })
        .expect("recompute");
    assert!(!recovered.is_hit());
    assert_eq!(recompute_calls.load(Ordering::Relaxed), 1);
    assert_eq!(recovered.bytes(), fresh.as_slice());

    // Bypass mode skips cache hits without error.
    let bypass_cache = open_cache(dir.path(), CacheControlMode::Bypass);
    assert_eq!(
        bypass_cache
            .lookup(&inputs, simple_validator)
            .expect("bypass lookup"),
        HostMirLookupOutcome::Miss(HostMirMissReason::Bypassed)
    );
}

#[cfg(feature = "package-mir")]
#[test]
fn validate_self_contained_mir_bytes_rejects_malformed_truncated_and_wrong_schema() {
    assert!(validate_self_contained_mir_bytes(b"not valid utf8 \xff").is_err());
    assert!(validate_self_contained_mir_bytes(b"(not a mir document)").is_err());
    assert!(validate_self_contained_mir_bytes(b"(mir (schema 4) (program").is_err());
    assert!(
        validate_self_contained_mir_bytes(
            b"(mir (schema 3) (program ()) (types ()) (layouts ()) (metadata ()) (symbols ()))"
        )
        .is_err()
    );
}
