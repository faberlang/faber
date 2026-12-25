//! Tests for the profile-specific host LIR cache contract and fail-closed revalidation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::ir_cache::{
    BlobMissReason, CacheControlMode, GenerationStore, PackageInstanceId, StorageBudget,
    StoreFaultPolicy,
};

fn sample_module() -> LogicalModuleId {
    let pkg = PackageInstanceId::new("app", "0.1.0", "root").expect("package id");
    LogicalModuleId::new(pkg, "src/main.fab").expect("module id")
}

fn sample_inputs() -> HostLirCacheKeyInputs {
    HostLirCacheKeyInputs {
        cache_schema_version: HOST_LIR_CACHE_SCHEMA_VERSION,
        wire_family: HostLirWireFamily::Legacy,
        lir_schema_version: 1,
        module: sample_module(),
        input_ir_digest: Sha256Hex::of_bytes(b"validated-mir-v1"),
        imported_interface_digests: BTreeMap::from([(
            "norma:console".to_owned(),
            Sha256Hex::of_bytes(b"iface-console-v1"),
        )]),
        producer_version: "1.40.0".to_owned(),
        producer_build_identity: Some("commit-deadbeef".to_owned()),
        edition: "balbus".to_owned(),
        target_id: HOST_LIR_PROFILE_CLIF_HOST.to_owned(),
        abi: HostLirAbiProfile::clif_host(),
        lowering: HostLirLoweringSettings::default(),
        package_transport: false,
    }
}

fn sample_payload() -> Vec<u8> {
    b"(lir (schema 1) (name \"main\") (functions (fn fn0 \"saluta\" (sig (cc fast) (params) (rets)) (block bb0 (ret)))))\n".to_vec()
}

fn simple_validator(bytes: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|err| format!("invalid utf8: {err}"))?;
    if !text.starts_with("(lir (schema 1)") {
        return Err("schema mismatch or invalid envelope".to_owned());
    }
    if !text.trim_end().ends_with(')') {
        return Err("truncated LIR payload".to_owned());
    }
    if text.contains("(target ") {
        return Err("unexpected legacy target field".to_owned());
    }
    Ok(())
}

fn open_cache(root: &std::path::Path, mode: CacheControlMode) -> HostLirCache {
    let store = GenerationStore::new(root);
    let managed = ManagedCache::new(
        store,
        mode,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    );
    HostLirCache::new(managed)
}

#[test]
fn host_lir_key_changes_independently_for_every_profile_abi_input_and_schema_field() {
    let base_inputs = sample_inputs();
    let base = HostLirCacheKey::derive(&base_inputs).expect("base key");

    // Identical inputs in different map/set insertion order match deterministically.
    let mut reordered = base_inputs.clone();
    let mut features = BTreeSet::new();
    for feature in base_inputs.abi.features.iter().rev() {
        features.insert(feature.clone());
    }
    reordered.abi.features = features;
    let mut imports = BTreeMap::new();
    imports.insert("b".to_owned(), Sha256Hex::of_bytes(b"2"));
    imports.insert("a".to_owned(), Sha256Hex::of_bytes(b"1"));
    reordered.imported_interface_digests = imports;
    let mut alt_order = reordered.clone();
    let mut imports_rev = BTreeMap::new();
    imports_rev.insert("a".to_owned(), Sha256Hex::of_bytes(b"1"));
    imports_rev.insert("b".to_owned(), Sha256Hex::of_bytes(b"2"));
    alt_order.imported_interface_digests = imports_rev;
    assert_eq!(
        HostLirCacheKey::derive(&reordered).expect("reordered"),
        HostLirCacheKey::derive(&alt_order).expect("alt order")
    );

    let mut cases: Vec<(&str, HostLirCacheKeyInputs)> = Vec::new();

    let mut wire_family = base_inputs.clone();
    wire_family.wire_family = HostLirWireFamily::Canonical;
    cases.push(("wire_family", wire_family));

    let mut lir_schema = base_inputs.clone();
    lir_schema.lir_schema_version = 2;
    cases.push(("lir_schema_version", lir_schema));

    let mut input_ir = base_inputs.clone();
    input_ir.input_ir_digest = Sha256Hex::of_bytes(b"validated-mir-v2");
    cases.push(("input_ir_digest", input_ir));

    let mut imported = base_inputs.clone();
    imported.imported_interface_digests.insert(
        "norma:console".to_owned(),
        Sha256Hex::of_bytes(b"iface-console-v2"),
    );
    cases.push(("imported_interface_digests", imported));

    let mut producer = base_inputs.clone();
    producer.producer_version = "1.41.0".to_owned();
    cases.push(("producer_version", producer));

    let mut build_id = base_inputs.clone();
    build_id.producer_build_identity = Some("commit-cafebabe".to_owned());
    cases.push(("producer_build_identity", build_id));

    let mut edition = base_inputs.clone();
    edition.edition = "other".to_owned();
    cases.push(("edition", edition));

    let mut target = base_inputs.clone();
    target.target_id = "aarch64-apple-darwin".to_owned();
    cases.push(("target_id", target));

    let mut ptr_bytes = base_inputs.clone();
    ptr_bytes.abi.ptr_bytes = 4;
    cases.push(("abi.ptr_bytes", ptr_bytes));

    let mut endian = base_inputs.clone();
    endian.abi.endian = HostLirEndian::Big;
    cases.push(("abi.endian", endian));

    let mut stack_align = base_inputs.clone();
    stack_align.abi.stack_align = 32;
    cases.push(("abi.stack_align", stack_align));

    let mut red_zone = base_inputs.clone();
    red_zone.abi.red_zone_bytes = 128;
    cases.push(("abi.red_zone_bytes", red_zone));

    let mut simd = base_inputs.clone();
    simd.abi.simd_bytes = 32;
    cases.push(("abi.simd_bytes", simd));

    let mut max_rets = base_inputs.clone();
    max_rets.abi.max_fast_returns = 1;
    cases.push(("abi.max_fast_returns", max_rets));

    let mut call_conv = base_inputs.clone();
    call_conv.abi.call_conv = "c".to_owned();
    cases.push(("abi.call_conv", call_conv));

    let mut layout_version = base_inputs.clone();
    layout_version.abi.layout_version = 2;
    cases.push(("abi.layout_version", layout_version));

    let mut features = base_inputs.clone();
    features.abi.features.remove("fma");
    cases.push(("abi.features", features));

    let mut thread_arena = base_inputs.clone();
    thread_arena.lowering.thread_arena = true;
    cases.push(("lowering.thread_arena", thread_arena));

    let mut inline_host_rt = base_inputs.clone();
    inline_host_rt.lowering.inline_host_rt = true;
    cases.push(("lowering.inline_host_rt", inline_host_rt));

    let mut infer_helpers = base_inputs.clone();
    infer_helpers.lowering.infer_kernel_helpers = true;
    cases.push(("lowering.infer_kernel_helpers", infer_helpers));

    let mut extra_switch = base_inputs.clone();
    extra_switch
        .lowering
        .extra_switches
        .insert("opt".to_owned(), "aggressive".to_owned());
    cases.push(("lowering.extra_switches", extra_switch));

    for (label, changed) in cases {
        let derived = HostLirCacheKey::derive(&changed).expect("changed key");
        assert_ne!(
            derived.digest(),
            base.digest(),
            "cache key must change when `{label}` changes"
        );
        assert_ne!(
            derived.derivation_key(),
            base.derivation_key(),
            "derivation key must change when `{label}` changes"
        );
    }
}

#[test]
fn host_lir_key_separates_package_transport_and_rejects_unknown_build_and_invalid_abi() {
    let base = HostLirCacheKey::derive(&sample_inputs()).expect("derive base host LIR key");
    let mut pkg = sample_inputs();
    pkg.package_transport = true;
    let pkg_key =
        HostLirCacheKey::derive(&pkg).expect("package LIR transport must derive a valid key");
    assert_ne!(
        pkg_key.digest(),
        base.digest(),
        "package_transport must separate outer cache key"
    );
    assert_ne!(
        pkg_key.derivation_key(),
        base.derivation_key(),
        "package_transport must separate derivation key"
    );

    let mut bad_cache_schema = sample_inputs();
    bad_cache_schema.cache_schema_version = 99;
    assert_eq!(
        HostLirCacheKey::derive(&bad_cache_schema).expect_err("unsupported cache schema"),
        HostLirCacheKeyError::UnsupportedCacheSchema {
            found: 99,
            expected: HOST_LIR_CACHE_SCHEMA_VERSION,
        }
    );

    for missing in [
        None,
        Some(""),
        Some("   "),
        Some("unknown"),
        Some("UNKNOWN"),
    ] {
        let mut unknown = sample_inputs();
        unknown.producer_build_identity = missing.map(str::to_owned);
        assert_eq!(
            HostLirCacheKey::derive(&unknown).expect_err("unknown build must fail closed"),
            HostLirCacheKeyError::UnknownProducerBuildIdentity
        );
    }

    let mut zero_ptr = sample_inputs();
    zero_ptr.abi.ptr_bytes = 0;
    assert!(matches!(
        HostLirCacheKey::derive(&zero_ptr),
        Err(HostLirCacheKeyError::InvalidField {
            field: "abi.ptr_bytes",
            ..
        })
    ));

    let mut bad_align = sample_inputs();
    bad_align.abi.stack_align = 12;
    assert!(matches!(
        HostLirCacheKey::derive(&bad_align),
        Err(HostLirCacheKeyError::InvalidField {
            field: "abi.stack_align",
            ..
        })
    ));

    let mut zero_layout = sample_inputs();
    zero_layout.abi.layout_version = 0;
    assert!(matches!(
        HostLirCacheKey::derive(&zero_layout),
        Err(HostLirCacheKeyError::InvalidField {
            field: "abi.layout_version",
            ..
        })
    ));

    let mut zero_schema = sample_inputs();
    zero_schema.lir_schema_version = 0;
    assert!(matches!(
        HostLirCacheKey::derive(&zero_schema),
        Err(HostLirCacheKeyError::InvalidField {
            field: "lir_schema_version",
            ..
        })
    ));
}

#[test]
fn host_lir_cache_hits_repeated_request_and_misses_on_input_abi_target_and_schema() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = open_cache(dir.path(), CacheControlMode::Enabled);
    let base = sample_inputs();
    let payload = sample_payload();
    let calls = AtomicUsize::new(0);

    // Cold miss computes, validates, and publishes.
    let first = cache
        .lookup_or_compute(&base, PayloadEncoding::Text, simple_validator, || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(payload.clone())
        })
        .expect("first compute");
    assert!(!first.is_hit());
    assert_eq!(first.miss_reason(), Some(&HostLirMissReason::NoGeneration));
    assert_eq!(first.bytes(), payload.as_slice());
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Repeated request hits without recomputing and matches clean output byte-for-byte.
    let second = cache
        .lookup_or_compute(&base, PayloadEncoding::Text, simple_validator, || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(b"(lir (schema 1) (name \"unexpected\"))\n".to_vec())
        })
        .expect("second hit");
    assert!(second.is_hit());
    assert_eq!(second.bytes(), payload.as_slice());
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Independent changes each miss cleanly and keep distinct profile slots intact.
    let mut changed_abi = base.clone();
    changed_abi.abi.red_zone_bytes = 128;
    let abi_miss = cache
        .lookup(&changed_abi, simple_validator)
        .expect("abi lookup");
    assert_eq!(
        abi_miss,
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );

    let mut changed_target = base.clone();
    changed_target.target_id = "x86_64-unknown-linux-gnu".to_owned();
    let target_miss = cache
        .lookup(&changed_target, simple_validator)
        .expect("target lookup");
    assert_eq!(
        target_miss,
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );

    let mut changed_schema = base.clone();
    changed_schema.lir_schema_version = 2;
    let schema_miss = cache
        .lookup(&changed_schema, simple_validator)
        .expect("schema lookup");
    assert_eq!(
        schema_miss,
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );

    // Publishing under a second ABI preserves the first ABI slot.
    let abi2_payload = b"(lir (schema 1) (name \"abi2\") (functions))\n".to_vec();
    let pub2 = cache
        .lookup_or_compute(
            &changed_abi,
            PayloadEncoding::Text,
            simple_validator,
            || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(abi2_payload.clone())
            },
        )
        .expect("abi2 compute");
    assert!(!pub2.is_hit());
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    let hit_base_again = cache
        .lookup(&base, simple_validator)
        .expect("base still cached");
    assert!(matches!(hit_base_again, HostLirLookupOutcome::Hit(ref a) if a.bytes == payload));
    let hit_abi2 = cache
        .lookup(&changed_abi, simple_validator)
        .expect("abi2 cached");
    assert!(matches!(hit_abi2, HostLirLookupOutcome::Hit(ref a) if a.bytes == abi2_payload));

    // Changing validated input IR on the same profile yields KeyMismatch (not EntryNotFound).
    let mut changed_input = base;
    changed_input.input_ir_digest = Sha256Hex::of_bytes(b"validated-mir-v2");
    let input_miss = cache
        .lookup(&changed_input, simple_validator)
        .expect("input lookup");
    assert!(matches!(
        input_miss,
        HostLirLookupOutcome::Miss(HostLirMissReason::KeyMismatch { .. })
    ));
}

#[test]
fn host_lir_cache_rejects_truncated_corrupted_and_invalid_payloads_and_recomputes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = open_cache(dir.path(), CacheControlMode::Enabled);
    let inputs = sample_inputs();
    let fresh = sample_payload();

    // 1. Seed a valid cached blob, then truncate it on disk.
    let published = cache
        .publish(&inputs, &fresh, PayloadEncoding::Text, simple_validator)
        .expect("publish");
    let HostLirPublishOutcome::Published { payload_digest, .. } = published else {
        panic!("expected published outcome");
    };
    let blob_path = cache
        .managed_cache()
        .store()
        .blobs()
        .blob_path(&payload_digest.sha256)
        .expect("blob path");
    fs::write(&blob_path, &fresh[..10]).expect("truncate blob");

    let miss_truncated = cache
        .lookup(&inputs, simple_validator)
        .expect("lookup truncated");
    assert!(matches!(
        miss_truncated,
        HostLirLookupOutcome::Miss(HostLirMissReason::InvalidBlob {
            reason: BlobMissReason::LengthMismatch { .. }
        })
    ));

    // Recompute recovers cleanly and restores the exact fresh output.
    let recovered = cache
        .lookup_or_compute(&inputs, PayloadEncoding::Text, simple_validator, || {
            Ok(fresh.clone())
        })
        .expect("recover from truncated blob");
    assert!(!recovered.is_hit());
    assert_eq!(recovered.bytes(), fresh.as_slice());

    // 2. Flip one byte in place (same length, bad SHA-256).
    let mut corrupted = fresh.clone();
    corrupted[18] = b'Z';
    fs::write(&blob_path, &corrupted).expect("corrupt blob");
    let miss_corrupt = cache
        .lookup(&inputs, simple_validator)
        .expect("lookup corrupt");
    assert!(matches!(
        miss_corrupt,
        HostLirLookupOutcome::Miss(HostLirMissReason::InvalidBlob {
            reason: BlobMissReason::DigestMismatch { .. }
        })
    ));

    // 3. Publish a syntactically valid blob with a matching SHA-256 that fails representation
    //    validation (e.g. schema mismatch or truncated S-expression).
    let bad_schema = b"(lir (schema 2) (name \"future\"))\n".to_vec();
    cache
        .publish(&inputs, &bad_schema, PayloadEncoding::Text, |_| Ok(()))
        .expect("seed bad schema with permissive validator");
    let miss_schema = cache
        .lookup(&inputs, simple_validator)
        .expect("lookup schema mismatch");
    assert!(matches!(
        miss_schema,
        HostLirLookupOutcome::Miss(HostLirMissReason::InvalidPayload { .. })
    ));

    let recomputed = cache
        .lookup_or_compute(&inputs, PayloadEncoding::Text, simple_validator, || {
            Ok(fresh.clone())
        })
        .expect("recompute after invalid payload");
    assert!(!recomputed.is_hit());
    assert_eq!(recomputed.bytes(), fresh.as_slice());

    // Invalid freshly computed payload is refused before publishing or returning.
    let mut other_inputs = inputs.clone();
    other_inputs.input_ir_digest = Sha256Hex::of_bytes(b"validated-mir-bad");
    let err = cache
        .lookup_or_compute(
            &other_inputs,
            PayloadEncoding::Text,
            simple_validator,
            || Ok(b"(lir (schema 1) (target \"clif-host\"))\n".to_vec()),
        )
        .expect_err("invalid computed payload must be refused");
    assert!(matches!(err, HostLirCacheError::InvalidPayload { .. }));
    assert!(matches!(
        cache
            .lookup(&other_inputs, simple_validator)
            .expect("lookup after refused compute"),
        HostLirLookupOutcome::Miss(HostLirMissReason::KeyMismatch { .. })
    ));
    assert!(matches!(
        cache
            .lookup(&inputs, simple_validator)
            .expect("prior good entry preserved"),
        HostLirLookupOutcome::Hit(ref artifact) if artifact.bytes == fresh
    ));
}

#[test]
fn host_lir_cache_honors_bypass_and_fail_open_degradation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let inputs = sample_inputs();
    let payload = sample_payload();

    let enabled = open_cache(dir.path(), CacheControlMode::Enabled);
    enabled
        .publish(&inputs, &payload, PayloadEncoding::Text, simple_validator)
        .expect("seed enabled cache");

    let bypassed = open_cache(dir.path(), CacheControlMode::Bypass);
    let outcome = bypassed
        .lookup_or_compute(&inputs, PayloadEncoding::Text, simple_validator, || {
            Ok(payload.clone())
        })
        .expect("bypass recomputes cleanly");
    assert!(!outcome.is_hit());
    assert_eq!(outcome.miss_reason(), Some(&HostLirMissReason::Bypassed));
    assert!(matches!(
        outcome,
        HostLirComputeOutcome::Recomputed {
            persisted: false,
            degradation: Some(CacheDegradationReason::Bypassed),
            ..
        }
    ));

    let readonly_dir = tempfile::tempdir().expect("readonly tempdir");
    let managed = ManagedCache::new(
        GenerationStore::new(readonly_dir.path()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    )
    .with_fault_injection(crate::ir_cache::FaultInjection::ReadOnly);
    let readonly = HostLirCache::new(managed);
    let degraded = readonly
        .lookup_or_compute(&inputs, PayloadEncoding::Text, simple_validator, || {
            Ok(payload.clone())
        })
        .expect("read-only fail-open returns validated output");
    assert!(matches!(
        degraded,
        HostLirComputeOutcome::Recomputed {
            persisted: false,
            degradation: Some(CacheDegradationReason::ReadOnly { .. }),
            ..
        }
    ));
    assert_eq!(degraded.bytes(), payload.as_slice());
}

#[test]
fn host_lir_read_artifact_io_error_honors_fault_policy() {
    let io_err =
        crate::ir_cache::GenerationStoreError::BlobStore(crate::ir_cache::BlobStoreError::Io {
            path: std::path::PathBuf::from("blobs/aa/fake.blob"),
            operation: "read",
            detail: "input/output error".to_owned(),
        });
    assert!(matches!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::FailOpen,
            "read host LIR artifact",
            io_err.clone()
        ),
        Ok(CacheDegradationReason::IoFailure { .. })
    ));
    assert!(matches!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::Strict,
            "read host LIR artifact",
            io_err
        ),
        Err(crate::ir_cache::MaintenanceError::BlobStore(
            crate::ir_cache::BlobStoreError::Io { .. }
        ))
    ));

    let unsafe_err = crate::ir_cache::GenerationStoreError::UnsafePath {
        path: std::path::PathBuf::from("blobs/aa/link.blob"),
        detail: "symlink refused".to_owned(),
    };
    assert!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::FailOpen,
            "read host LIR artifact",
            unsafe_err
        )
        .is_err(),
        "unsafe path errors must never fail open"
    );
}
