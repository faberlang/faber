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
        imported_function_params_digest: Sha256Hex::of_bytes(b"imported-params-v1"),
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
        policy: HostMirLoweringPolicy::plain_host(true),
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
            format!(
                "__imported_function_params__={}",
                base_inputs.imported_function_params_digest.as_str()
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

    let mut imported_params = base_inputs.clone();
    imported_params.imported_function_params_digest = Sha256Hex::of_bytes(b"imported-params-v2");
    cases.push(("imported_function_params_digest", imported_params));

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

    // Mutate helper inference policy -> separate TierProfile slot -> EntryNotFound miss.
    let mut no_helpers = base.clone();
    no_helpers.policy.infer_kernel_helpers = false;
    assert_eq!(
        cache
            .lookup(&no_helpers, simple_validator)
            .expect("helpers lookup"),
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

#[test]
fn host_mir_profiles_and_host_lir_coexist_in_shared_store() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mir_cache = open_cache(dir.path(), CacheControlMode::Enabled);
    let lir_cache = crate::ir_cache::HostLirCache::new(ManagedCache::new(
        GenerationStore::new(dir.path()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::Strict,
    ));

    let mir_a = sample_inputs();
    let mut mir_b = sample_inputs();
    mir_b.policy.infer_kernel_helpers = false;
    mir_b.policy.profile_id = "plain-host-no-helpers".to_owned();

    let mir_payload_a = sample_payload();
    let mut mir_payload_b = sample_payload();
    mir_payload_b.extend_from_slice(b" ");

    let pkg = mir_a.module.package.clone();
    let lir_inputs = crate::ir_cache::HostLirCacheKeyInputs {
        cache_schema_version: crate::ir_cache::HOST_LIR_CACHE_SCHEMA_VERSION,
        wire_family: crate::ir_cache::HostLirWireFamily::Legacy,
        lir_schema_version: 1,
        module: LogicalModuleId::new(pkg, "src/lib.fab").expect("lir module"),
        input_ir_digest: Sha256Hex::of_bytes(b"validated-mir-v1"),
        imported_interface_digests: BTreeMap::new(),
        producer_version: mir_a.producer_version.clone(),
        producer_build_identity: mir_a.producer_build_identity.clone(),
        edition: mir_a.edition.clone(),
        target_id: crate::ir_cache::HOST_LIR_PROFILE_CLIF_HOST.to_owned(),
        abi: crate::ir_cache::HostLirAbiProfile::clif_host(),
        lowering: crate::ir_cache::HostLirLoweringSettings::default(),
        package_transport: false,
    };
    let lir_payload = b"(lir (schema 1) (target clif-host))";

    mir_cache
        .publish(
            &mir_a,
            &mir_payload_a,
            PayloadEncoding::Text,
            simple_validator,
        )
        .expect("publish mir a");
    mir_cache
        .publish(
            &mir_b,
            &mir_payload_b,
            PayloadEncoding::Text,
            simple_validator,
        )
        .expect("publish mir b");
    lir_cache
        .publish(&lir_inputs, lir_payload, PayloadEncoding::Text, |bytes| {
            if bytes.starts_with(b"(lir ") {
                Ok(())
            } else {
                Err("bad lir".to_owned())
            }
        })
        .expect("publish lir");

    // All sibling profiles and tiers remain independently hittable in the shared store.
    assert!(matches!(
        mir_cache
            .lookup(&mir_a, simple_validator)
            .expect("lookup mir a"),
        HostMirLookupOutcome::Hit(_)
    ));
    assert!(matches!(
        mir_cache
            .lookup(&mir_b, simple_validator)
            .expect("lookup mir b"),
        HostMirLookupOutcome::Hit(_)
    ));
    assert!(matches!(
        lir_cache
            .lookup(&lir_inputs, |bytes| {
                if bytes.starts_with(b"(lir ") {
                    Ok(())
                } else {
                    Err("bad lir".to_owned())
                }
            })
            .expect("lookup lir"),
        crate::ir_cache::HostLirLookupOutcome::Hit(_)
    ));
}

#[test]
fn host_mir_read_artifact_io_error_honors_fault_policy() {
    let io_err =
        crate::ir_cache::GenerationStoreError::BlobStore(crate::ir_cache::BlobStoreError::Io {
            path: std::path::PathBuf::from("blobs/aa/fake.blob"),
            operation: "read",
            detail: "input/output error".to_owned(),
        });
    assert!(matches!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::FailOpen,
            "read host MIR artifact",
            io_err.clone()
        ),
        Ok(crate::ir_cache::CacheDegradationReason::IoFailure { .. })
    ));
    assert!(matches!(
        super::classify_read_artifact_error(
            StoreFaultPolicy::Strict,
            "read host MIR artifact",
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
            "read host MIR artifact",
            unsafe_err
        )
        .is_err(),
        "unsafe path errors must never fail open"
    );
}

#[test]
fn host_mir_cache_stamps_omit_edge_guard_fields_and_reject_legacy_schema() {
    let policy = HostMirLoweringPolicy::plain_host(true);
    let json = serde_json::to_string(&policy).expect("serialize policy");
    assert!(!json.contains("omit_mir_edge_guard"), "{json}");
    assert!(!json.contains("range_guard_i64_edges"), "{json}");

    let tier_profile = policy.to_tier_profile().expect("tier profile");
    let tier_json = serde_json::to_string(&tier_profile).expect("serialize tier profile");
    assert!(!tier_json.contains("omit_mir_edge_guard"), "{tier_json}");
    assert!(!tier_json.contains("range_guard_i64_edges"), "{tier_json}");

    let legacy_policy_json = r#"{"mir_schema_version":4,"device_kernels":false,"infer_kernel_helpers":true,"omit_mir_edge_guard":false,"air_lanes_as_host":false,"no_fuse":false,"profile_id":"plain-host"}"#;
    assert!(
        serde_json::from_str::<HostMirLoweringPolicy>(legacy_policy_json).is_err(),
        "legacy HostMirLoweringPolicy carrying omit_mir_edge_guard must fail closed"
    );

    let legacy_tier_json = r#"{"schema_version":4,"provider_carriage":"not_applicable","policy":{"kind":"mir","device_kernels":false,"infer_kernel_helpers":true,"range_guard_i64_edges":true}}"#;
    assert!(
        serde_json::from_str::<TierProfile>(legacy_tier_json).is_err(),
        "legacy TierProfile::Mir carrying range_guard_i64_edges must fail closed"
    );

    let mut legacy_schema = sample_inputs();
    legacy_schema.cache_schema_version = 1;
    assert_eq!(
        HostMirCacheKey::derive(&legacy_schema),
        Err(HostMirCacheKeyError::UnsupportedCacheSchema {
            found: 1,
            expected: HOST_MIR_CACHE_SCHEMA_VERSION,
        })
    );
}

#[cfg(feature = "package-mir")]
#[test]
fn compute_imported_function_params_digest_tracks_mode_type_default_order_and_fails_closed() {
    use radix_mir_lower::lower::ImportedCallableParam;
    use radix_module::hir::{HirExpression, HirExpressionKind, HirId, HirLiteral};
    use radix_types::{AccessMarker, DefId, Primitive, Type, TypeId, TypeTable};
    use std::collections::HashMap;

    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let float_ty = types.primitive(Primitive::Float);
    let ref_int_ty = types.access_marker(AccessMarker::Ref, int_ty);
    let mut_int_ty = types.access_marker(AccessMarker::Mut, int_ty);
    let own_int_ty = types.access_marker(AccessMarker::Own, int_ty);
    let copy_int_ty = types.access_marker(AccessMarker::Copy, int_ty);

    let mut rec_a = handroll::FxHashMap::default();
    rec_a.insert(radix_module::lexer::Symbol(1), int_ty);
    rec_a.insert(radix_module::lexer::Symbol(2), float_ty);
    let rec_ty_a = types.intern(Type::Record(rec_a));

    let mut rec_b = handroll::FxHashMap::default();
    rec_b.insert(radix_module::lexer::Symbol(2), float_ty);
    rec_b.insert(radix_module::lexer::Symbol(1), int_ty);
    let rec_ty_b = types.intern(Type::Record(rec_b));

    let int_default = |v: u64| HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(v)),
        ty: Some(int_ty),
        span: Default::default(),
    };

    let base_params = HashMap::from([
        (
            DefId(10),
            vec![
                ImportedCallableParam {
                    ty: Some(ref_int_ty),
                    optional: false,
                    default: None,
                },
                ImportedCallableParam {
                    ty: Some(int_ty),
                    optional: true,
                    default: Some(int_default(7)),
                },
            ],
        ),
        (
            DefId(20),
            vec![ImportedCallableParam {
                ty: None,
                optional: false,
                default: None,
            }],
        ),
    ]);
    let base_digest =
        compute_imported_function_params_digest(&types, &base_params).expect("base digest");

    // Reversed HashMap insertion order must yield the exact same digest.
    let mut reversed_map = HashMap::new();
    reversed_map.insert(DefId(20), base_params[&DefId(20)].clone());
    reversed_map.insert(DefId(10), base_params[&DefId(10)].clone());
    assert_eq!(
        compute_imported_function_params_digest(&types, &reversed_map).expect("reversed"),
        base_digest
    );

    // Every semantic mutation must produce a distinct digest.
    let mut default_changed = base_params.clone();
    default_changed.get_mut(&DefId(10)).expect("entry")[1].default = Some(int_default(8));
    assert_ne!(
        compute_imported_function_params_digest(&types, &default_changed).expect("default"),
        base_digest
    );

    let mut optional_changed = base_params.clone();
    optional_changed.get_mut(&DefId(10)).expect("entry")[1].optional = false;
    assert_ne!(
        compute_imported_function_params_digest(&types, &optional_changed).expect("optional"),
        base_digest
    );

    for (label, mode_ty) in [
        ("owned", int_ty),
        ("mut", mut_int_ty),
        ("own", own_int_ty),
        ("copy", copy_int_ty),
    ] {
        let mut mode_changed = base_params.clone();
        mode_changed.get_mut(&DefId(10)).expect("entry")[0].ty = Some(mode_ty);
        assert_ne!(
            compute_imported_function_params_digest(&types, &mode_changed).expect(label),
            base_digest,
            "mode change `{label}` must invalidate digest"
        );
    }

    let mut type_changed = base_params.clone();
    type_changed.get_mut(&DefId(10)).expect("entry")[1].ty = Some(float_ty);
    assert_ne!(
        compute_imported_function_params_digest(&types, &type_changed).expect("type"),
        base_digest
    );

    let mut reordered = base_params.clone();
    reordered.get_mut(&DefId(10)).expect("entry").reverse();
    assert_ne!(
        compute_imported_function_params_digest(&types, &reordered).expect("reordered"),
        base_digest
    );

    // Record types hash fields in sorted symbol order.
    let rec_params_a = HashMap::from([(
        DefId(30),
        vec![ImportedCallableParam {
            ty: Some(rec_ty_a),
            optional: false,
            default: None,
        }],
    )]);
    let rec_params_b = HashMap::from([(
        DefId(30),
        vec![ImportedCallableParam {
            ty: Some(rec_ty_b),
            optional: false,
            default: None,
        }],
    )]);
    assert_eq!(
        compute_imported_function_params_digest(&types, &rec_params_a).expect("rec a"),
        compute_imported_function_params_digest(&types, &rec_params_b).expect("rec b")
    );

    // Out-of-bounds TypeId fails closed.
    let bad_ty = HashMap::from([(
        DefId(40),
        vec![ImportedCallableParam {
            ty: Some(TypeId(999_999)),
            optional: false,
            default: None,
        }],
    )]);
    assert!(compute_imported_function_params_digest(&types, &bad_ty).is_err());

    // Non-finite float default fails closed.
    let nan_default = HashMap::from([(
        DefId(50),
        vec![ImportedCallableParam {
            ty: Some(float_ty),
            optional: true,
            default: Some(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Float(f64::NAN)),
                ty: Some(float_ty),
                span: Default::default(),
            }),
        }],
    )]);
    assert!(compute_imported_function_params_digest(&types, &nan_default).is_err());
}

fn sample_inputs_for_module(path: &str, source_tag: &[u8]) -> HostMirCacheKeyInputs {
    let mut inputs = sample_inputs();
    inputs.module =
        LogicalModuleId::new(inputs.module.package.clone(), path).expect("sibling module id");
    inputs.source_digest = Sha256Hex::of_bytes(source_tag);
    inputs
}

#[test]
fn host_mir_lookup_session_reuses_single_v2_snapshot_and_batches_publishes() {
    use crate::ir_cache::{V2HeadRoute, V2LockContentionStatus, V2Store};

    let dir = tempfile::tempdir().expect("tempdir");
    let route = V2HeadRoute::clif_mir();
    let v2 = V2Store::new(dir.path());
    let cache = HostMirCache::new(ManagedCache::new(
        GenerationStore::for_v2_route(dir.path(), route.clone()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    ));

    let mod_a = sample_inputs_for_module("src/a.fab", b"src-a-v1");
    let mod_b = sample_inputs_for_module("src/b.fab", b"src-b-v1");
    let mod_c = sample_inputs_for_module("src/c.fab", b"src-c-v1");
    let payload_a = sample_payload();
    let payload_b =
        b"(mir (schema 4) (program (b)) (types ()) (layouts ()) (metadata ()) (symbols ()))\n"
            .to_vec();
    let payload_c =
        b"(mir (schema 4) (program (c)) (types ()) (layouts ()) (metadata ()) (symbols ()))\n"
            .to_vec();

    // Empty batch performs zero commits.
    assert_eq!(
        cache
            .publish_prevalidated_batch(&[], PayloadEncoding::Text)
            .expect("empty batch"),
        HostMirBatchPublishOutcome::Empty
    );

    // Batch-publish three sibling units in a single generation commit (sequence == 1).
    let batch_outcome = cache
        .publish_prevalidated_batch(
            &[
                (mod_a.clone(), payload_a.clone()),
                (mod_b.clone(), payload_b.clone()),
                (mod_c.clone(), payload_c.clone()),
            ],
            PayloadEncoding::Text,
        )
        .expect("batch publish");
    assert_eq!(
        batch_outcome,
        HostMirBatchPublishOutcome::Published {
            published_count: 3,
            commit_outcomes: vec![CommitOutcome::Committed],
        }
    );
    let snap_after_first = v2
        .open_snapshot_metadata_for(&route)
        .expect("open metadata")
        .into_option()
        .expect("snapshot present");
    assert_eq!(snap_after_first.sequence(), 1);
    drop(snap_after_first);

    // Open one session: it holds the shared lifetime lock while alive.
    let session = cache.open_lookup_session().expect("open session");
    assert!(session.is_open());
    assert_eq!(v2.probe_locks().lifetime, V2LockContentionStatus::Contended);

    // All three siblings hit from the single pinned snapshot.
    for (inputs, expected) in [
        (&mod_a, &payload_a),
        (&mod_b, &payload_b),
        (&mod_c, &payload_c),
    ] {
        let hit = session
            .lookup_decoded(inputs, |bytes| {
                simple_validator(bytes)?;
                Ok(bytes.to_vec())
            })
            .expect("session lookup");
        match hit {
            HostMirDecodedLookupOutcome::Hit { value, .. } => assert_eq!(&value, expected),
            HostMirDecodedLookupOutcome::Miss(reason) => {
                panic!("expected session hit, got miss: {reason}")
            }
        }
    }

    // Mutated sibling misses cleanly on key mismatch.
    let mut mod_b_changed = mod_b.clone();
    mod_b_changed.source_digest = Sha256Hex::of_bytes(b"src-b-v2");
    assert!(matches!(
        session
            .lookup_decoded(&mod_b_changed, |bytes| Ok(bytes.to_vec()))
            .expect("changed lookup"),
        HostMirDecodedLookupOutcome::Miss(HostMirMissReason::KeyMismatch { .. })
    ));

    // A concurrent commit published by another handle is invisible to the open session, proving
    // lookups do not reopen heads/clif-mir.json or reparse newer manifests.
    let mod_d = sample_inputs_for_module("src/d.fab", b"src-d-v1");
    let payload_d =
        b"(mir (schema 4) (program (d)) (types ()) (layouts ()) (metadata ()) (symbols ()))\n"
            .to_vec();
    cache
        .publish_prevalidated_batch(&[(mod_d.clone(), payload_d.clone())], PayloadEncoding::Text)
        .expect("concurrent publish");
    assert!(matches!(
        session
            .lookup_decoded(&mod_d, |bytes| Ok(bytes.to_vec()))
            .expect("session isolation lookup"),
        HostMirDecodedLookupOutcome::Miss(HostMirMissReason::EntryNotFound)
    ));

    // Dropping the session releases the shared lifetime lock cleanly before subsequent writes.
    drop(session);
    assert_eq!(v2.probe_locks().lifetime, V2LockContentionStatus::Available);

    // A fresh session sees the newly committed generation and hits all four siblings.
    let refreshed = cache.open_lookup_session().expect("reopen session");
    for (inputs, expected) in [
        (&mod_a, &payload_a),
        (&mod_b, &payload_b),
        (&mod_c, &payload_c),
        (&mod_d, &payload_d),
    ] {
        let hit = refreshed
            .lookup(inputs, simple_validator)
            .expect("refreshed lookup");
        match hit {
            HostMirLookupOutcome::Hit(artifact) => assert_eq!(&artifact.bytes, expected),
            HostMirLookupOutcome::Miss(reason) => {
                panic!("expected refreshed hit, got miss: {reason}")
            }
        }
    }
    drop(refreshed);

    let snap_after_second = v2
        .open_snapshot_metadata_for(&route)
        .expect("open metadata 2")
        .into_option()
        .expect("snapshot 2 present");
    assert_eq!(snap_after_second.sequence(), 2);
}
