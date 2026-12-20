//! Integration and contract tests for profile-keyed standalone AIR caching.

use std::collections::{BTreeMap, BTreeSet};

use radix_module::driver::{Config, Session};
use radix_module::services::air_validation;

use super::{
    AirMathPolicy, CachedDiagnosticIdentity, STANDALONE_AIR_CACHE_SCHEMA_VERSION,
    StandaloneAirAdmissionFacts, StandaloneAirCacheError, StandaloneAirCacheOutcome,
    StandaloneAirCacheRecord, StandaloneAirCacheRequest, StandaloneAirDependencyEvidence,
    StandaloneAirMissReason, StandaloneAirMode, StandaloneAirRoute, StandaloneAirTransformProfile,
    derive_standalone_air_key, emit_or_load_standalone_air,
    emit_or_load_standalone_air_with_emitter, validate_standalone_air_section,
};
use crate::ir_cache::{
    ArtifactTier, CacheControlMode, CommandMode, DiagnosticCapPolicy, EffectivePolicyFingerprint,
    EntryMetadata, GenerationManifest, GenerationStore, LogicalModuleId, MergeConflictPolicy,
    ModeAndLintPolicy, ModuleArtifactRecord, POLICY_FINGERPRINT_SCHEMA_VERSION,
    PackageDerivationInputs, PackageInstanceId, PayloadEncoding, ProducerIdentity,
    ReaderPackFingerprint, STORE_SCHEMA_VERSION, Sha256Hex, SourcePolicyInputs, StoreFaultPolicy,
    TargetPolicyInputs, TierLoweringPolicy, compute_package_derivation_inputs_digest,
};

fn test_module(source_path: &str) -> LogicalModuleId {
    let package = PackageInstanceId::new("air_demo", "0.1.0", "root").expect("package id");
    LogicalModuleId::new(package, source_path).expect("module id")
}

fn policy_for_profile(profile: &StandaloneAirTransformProfile) -> EffectivePolicyFingerprint {
    let mut features = BTreeSet::new();
    features.insert("device".to_owned());

    EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: "1.40.0".to_owned(),
            build_identity: Some("git:0123456789abcdef".to_owned()),
            features,
        },
        reader: ReaderPackFingerprint {
            locale_name: "en".to_owned(),
            rows_digest: Sha256Hex::of_bytes(b"en-pack-rows-v1"),
            explicit_selection: false,
            identity_library_member_surfaces: false,
        },
        source: SourcePolicyInputs {
            edition: "balbus".to_owned(),
            edition_explicit: false,
            frontmatter: BTreeMap::new(),
        },
        mode: ModeAndLintPolicy {
            command_mode: CommandMode::Emit,
            is_test_section: false,
            self_test_import: None,
            deny_warnings: false,
            deny_deprecated: false,
            rules: Vec::new(),
            cap: DiagnosticCapPolicy::None,
            complexity_budget: None,
            kernel_complexity_budget: None,
            header_comment_budget: None,
            lint_annotation_bindings: BTreeMap::new(),
        },
        embedded_inputs: BTreeMap::new(),
        tier_lowering: TierLoweringPolicy {
            profile: profile.to_tier_profile().expect("tier profile"),
            wire_shape_digest: Sha256Hex::of_bytes(b"air-sexp-schema-1"),
            omit_mir_edge_guard: false,
            deny_kernel_tiers: profile.deny_kernel_tiers,
            deterministic_kernels: profile.deterministic_kernels,
            providers_none: false,
            no_fuse: profile.no_fuse,
            preserve_imported_param_access_markers: true,
            allow_bodyless_functions: false,
            cross_module_numeric_specialize: "refuse_and_prune".to_owned(),
            device_mode: "explicit".to_owned(),
            kernel_lowering: "device".to_owned(),
            stream_chunk_bytes: None,
            extra_lowering_switches: BTreeMap::new(),
        },
        target: TargetPolicyInputs {
            target_identity: "air".to_owned(),
            target_explicit: true,
            plugin_compatibility: None,
            target_knobs: BTreeMap::new(),
            function_bindings: BTreeMap::new(),
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    }
}

fn make_request<'a>(
    module: LogicalModuleId,
    source_name: &'a str,
    raw_source: &'a str,
    transform_profile: StandaloneAirTransformProfile,
    dependency_evidence: StandaloneAirDependencyEvidence,
    policy_fingerprint: &'a EffectivePolicyFingerprint,
    config: Config,
) -> StandaloneAirCacheRequest<'a> {
    make_mode_request(
        StandaloneAirMode::StrictModule,
        module,
        source_name,
        raw_source,
        transform_profile,
        dependency_evidence,
        policy_fingerprint,
        config,
    )
}

#[allow(clippy::too_many_arguments)]
fn make_mode_request<'a>(
    mode: StandaloneAirMode,
    module: LogicalModuleId,
    source_name: &'a str,
    raw_source: &'a str,
    transform_profile: StandaloneAirTransformProfile,
    dependency_evidence: StandaloneAirDependencyEvidence,
    policy_fingerprint: &'a EffectivePolicyFingerprint,
    config: Config,
) -> StandaloneAirCacheRequest<'a> {
    StandaloneAirCacheRequest {
        route: StandaloneAirRoute::Standalone,
        mode,
        module,
        display_name: Some("kernel".to_owned()),
        source_name,
        raw_source,
        producer_version: "1.40.0",
        producer_build_identity: Some("git:0123456789abcdef"),
        edition: "balbus",
        transform_profile,
        dependency_evidence,
        policy_fingerprint,
        control_mode: CacheControlMode::Enabled,
        fault_policy: StoreFaultPolicy::Strict,
        config,
    }
}

const STANDALONE_RECORD_SOURCE: &str = r#"+++
locale = "en"
+++
type Weights = record<w: tf32[2], b: tf32[2]>
@ faber { lane = "air" }
fn loss(Weights m) → f32 {
    return (m.w + m.b).sum()
}
"#;

#[test]
fn canonical_authored_exact_math_policy_is_accepted_and_distinct_from_materialized() {
    let canonical = StandaloneAirTransformProfile::canonical(1);
    assert_eq!(canonical.math_policy, AirMathPolicy::AuthoredExact);
    assert!(canonical.tag_exact_values);
    assert!(!canonical.record_to_tuple_projection);
    assert!(canonical.dense_type_id_remap);
    assert!(canonical.validate().is_ok());

    #[cfg(feature = "device")]
    assert_eq!(
        canonical.transform_sequence,
        radix_module::services::AIR_TRANSFORM_SEQUENCE
            .iter()
            .map(|step| (*step).to_owned())
            .collect::<Vec<_>>()
    );

    let mut legacy_materialized = canonical.clone();
    legacy_materialized.math_policy = AirMathPolicy::MaterializedExecutable;
    assert_ne!(canonical.digest(), legacy_materialized.digest());
    let err = legacy_materialized
        .validate()
        .expect_err("legacy MaterializedExecutable must be refused for canonical AIR caching");
    assert!(matches!(
        err,
        StandaloneAirCacheError::InvalidProfile { .. }
    ));

    let mut untagged = canonical.clone();
    untagged.tag_exact_values = false;
    assert!(untagged.validate().is_err());

    let mut projected = canonical;
    projected.record_to_tuple_projection = true;
    assert!(projected.validate().is_err());
}

#[test]
fn transform_mutations_produce_distinct_derivation_keys() {
    let module = test_module("src/kernel.fab");
    let source_digest = Sha256Hex::of_bytes(STANDALONE_RECORD_SOURCE.as_bytes());
    let deps = BTreeMap::new();
    let base = StandaloneAirTransformProfile::canonical(1);
    let base_policy = policy_for_profile(&base).compute_digest().expect("digest");
    let (base_key, _) = derive_standalone_air_key(
        &module,
        &source_digest,
        "1.40.0",
        "git:0123456789abcdef",
        "balbus",
        &base,
        &base_policy,
        &deps,
    )
    .expect("base key");

    let mut no_fuse = base.clone();
    no_fuse.no_fuse = true;
    let mut deterministic = base.clone();
    deterministic.deterministic_kernels = true;
    let mut safe = base.clone();
    safe.deny_kernel_tiers = true;
    let mut reordered = base.clone();
    reordered.transform_sequence.swap(0, 1);
    let mut extra = base.clone();
    extra
        .extra_options
        .insert("tile_size".to_owned(), "16".to_owned());

    for mutated in [no_fuse, deterministic, safe, reordered, extra] {
        let mut_policy = policy_for_profile(&mutated)
            .compute_digest()
            .expect("mut policy digest");
        let (mut_key, _) = derive_standalone_air_key(
            &module,
            &source_digest,
            "1.40.0",
            "git:0123456789abcdef",
            "balbus",
            &mutated,
            &mut_policy,
            &deps,
        )
        .expect("mut key");
        assert_ne!(base_key, mut_key);
    }
}

#[cfg(feature = "device")]
#[test]
fn clean_emit_then_repeated_hit_matches_fresh_and_skips_reemit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path().join("cache"));
    let config = Config::default().with_dev_locale_root();
    let profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let policy = policy_for_profile(&profile);
    let module = test_module("src/loss.fab");

    let fresh_expected = radix_module::services::emit_standalone_air_document_with_evidence(
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        config.clone(),
    )
    .expect("fresh standalone AIR");
    let expected_diags: Vec<CachedDiagnosticIdentity> = fresh_expected
        .diagnostics
        .iter()
        .map(CachedDiagnosticIdentity::from_diagnostic)
        .collect();

    // First call: clean miss and publish.
    let mut emit_calls = 0usize;
    let req = make_request(
        module.clone(),
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let first = emit_or_load_standalone_air_with_emitter(&store, &req, |r| {
        emit_calls += 1;
        super::emit_fresh_standalone_air(r)
    })
    .expect("first emit");
    assert_eq!(emit_calls, 1);
    assert!(matches!(
        first.outcome,
        StandaloneAirCacheOutcome::MissAndPublished {
            reason: StandaloneAirMissReason::GenerationMissing,
            ..
        }
    ));
    assert_eq!(first.text, fresh_expected.text);
    assert_eq!(first.payload, fresh_expected.payload);
    assert_eq!(first.schema_version, fresh_expected.schema_version);
    assert_eq!(first.diagnostics, expected_diags);

    // Second call: repeated standalone hit without invoking the emitter.
    let second = emit_or_load_standalone_air_with_emitter(&store, &req, |r| {
        emit_calls += 1;
        super::emit_fresh_standalone_air(r)
    })
    .expect("second hit");
    assert_eq!(emit_calls, 1, "cache hit must not re-run emitter");
    assert!(matches!(
        second.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
    assert_eq!(second.text, fresh_expected.text);
    assert_eq!(second.payload, fresh_expected.payload);
    assert_eq!(second.schema_version, fresh_expected.schema_version);
    assert_eq!(second.diagnostics, expected_diags);
    assert!(
        !second.diagnostics.is_empty(),
        "fixture should exercise non-empty diagnostic identity round-trip"
    );

    // Confirm standalone and portable AIR now emit byte-identical canonical AIR,
    // preserving structural records and field names for downstream consumers to project.
    let portable = radix_module::services::emit_portable_air_document(
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        config,
    )
    .expect("portable AIR preserves canonical records");
    assert_eq!(second.text, portable.text);
    assert!(second.text.contains("(record "), "{}", second.text);
    assert!(second.text.contains("(field \""), "{}", second.text);
}

#[cfg(feature = "device")]
#[test]
fn transform_option_mutation_misses_recomputes_and_preserves_prior_profile() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path().join("cache"));
    let module = test_module("src/loss.fab");

    let config_a = Config::default().with_dev_locale_root();
    let profile_a = StandaloneAirTransformProfile::for_config(&config_a, air_validation::SCHEMA);
    let policy_a = policy_for_profile(&profile_a);
    let req_a = make_request(
        module.clone(),
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile_a.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy_a,
        config_a,
    );
    let first = emit_or_load_standalone_air(&store, &req_a).expect("profile A emit");
    assert!(matches!(
        first.outcome,
        StandaloneAirCacheOutcome::MissAndPublished { .. }
    ));

    // Mutate one transform option (`deterministic_kernels = true`).
    let mut config_b = Config::default().with_dev_locale_root();
    config_b.deterministic_kernels = true;
    let profile_b = StandaloneAirTransformProfile::for_config(&config_b, air_validation::SCHEMA);
    let policy_b = policy_for_profile(&profile_b);
    let req_b = make_request(
        module,
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile_b,
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy_b,
        config_b,
    );
    let second = emit_or_load_standalone_air(&store, &req_b).expect("profile B emit");
    assert!(matches!(
        second.outcome,
        StandaloneAirCacheOutcome::MissAndPublished {
            reason: StandaloneAirMissReason::ArtifactMissing,
            ..
        }
    ));
    assert_ne!(first.derivation_key, second.derivation_key);
    assert_ne!(first.profile_id, second.profile_id);
    assert_eq!(first.text, second.text);

    // Prior profile A remains independently hittable after profile B merges into head.
    let hit_a = emit_or_load_standalone_air(&store, &req_a).expect("profile A hit");
    assert!(matches!(
        hit_a.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
}

#[cfg(feature = "device")]
#[test]
fn dependency_mutation_misses_while_body_only_edit_stays_hit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let provider_path = dir.path().join("provider.fab");
    let consumer_path = dir.path().join("consumer.fab");
    let store = GenerationStore::new(dir.path().join("cache"));

    std::fs::write(
        &provider_path,
        "@ public\nfn double(int x) → int {\n    return x + x\n}\n",
    )
    .expect("write provider");
    let consumer_source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"./provider\" let provider\n",
        "@ faber { lane = \"air\" }\n",
        "fn scale_sum(tf32[2] x) → f32 {\n",
        "    return (x + x).sum()\n",
        "}\n",
    );
    std::fs::write(&consumer_path, consumer_source).expect("write consumer");

    let config = Config::default().with_dev_locale_root();
    let consumer_name = consumer_path.display().to_string();
    let read_dep_map = |cfg: &Config| -> BTreeMap<String, Sha256Hex> {
        let mut cfg = cfg
            .clone()
            .with_target(radix_module::codegen::Target::MirStepper);
        cfg.keep_authored_constants = true;
        let session = Session::new(cfg);
        let prepared = radix_module::program::prepare_program_module_for_name(
            &consumer_name,
            consumer_source,
            &session,
        )
        .expect("prepare consumer");
        let analysis = radix_module::driver::analyze_source(
            &prepared.session,
            &consumer_name,
            consumer_source,
            radix_module::driver::AnalyzeRequest {
                cli_program: None,
                contract: prepared.contract.clone(),
            },
        )
        .expect("analyze consumer");
        let digests = radix_module::driver::portable_hir_imported_interface_digests(
            &analysis.hir,
            &analysis.interner,
            &prepared.contract,
        )
        .expect("complete dependency digests");
        digests
            .into_iter()
            .enumerate()
            .map(|(index, digest)| {
                (
                    format!("import:{index}"),
                    Sha256Hex::parse("dep", digest).expect("sha256"),
                )
            })
            .collect()
    };

    let deps_v1 = read_dep_map(&config);
    assert_eq!(deps_v1.len(), 1);
    let profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let policy = policy_for_profile(&profile);
    let module = test_module("src/consumer.fab");

    let req_v1 = make_request(
        module.clone(),
        &consumer_name,
        consumer_source,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(deps_v1),
        &policy,
        config.clone(),
    );
    let first = emit_or_load_standalone_air(&store, &req_v1).expect("v1 emit");
    assert!(matches!(
        first.outcome,
        StandaloneAirCacheOutcome::MissAndPublished { .. }
    ));

    // Provider body-only edit keeps the exported interface digest unchanged -> cache hit.
    std::fs::write(
        &provider_path,
        "# body-only edit\n@ public\nfn double(int x) → int {\n    let int y ← x * 2\n    return y\n}\n",
    )
    .expect("rewrite provider body");
    let deps_v2 = read_dep_map(&config);
    let req_v2 = make_request(
        module.clone(),
        &consumer_name,
        consumer_source,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(deps_v2),
        &policy,
        config.clone(),
    );
    let second = emit_or_load_standalone_air(&store, &req_v2).expect("v2 hit");
    assert!(matches!(
        second.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));

    // Public interface mutation changes dependency digest -> cache miss and fresh recompute.
    std::fs::write(
        &provider_path,
        "@ public\nfn double(int x) → int {\n    return x + x\n}\n\n@ public\nfn extra() → int {\n    return 1\n}\n",
    )
    .expect("rewrite provider interface");
    let deps_v3 = read_dep_map(&config);
    let req_v3 = make_request(
        module.clone(),
        &consumer_name,
        consumer_source,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(deps_v3),
        &policy,
        config.clone(),
    );
    let third = emit_or_load_standalone_air(&store, &req_v3).expect("v3 miss");
    assert!(matches!(
        third.outcome,
        StandaloneAirCacheOutcome::MissAndPublished { .. }
    ));
    assert_ne!(first.derivation_key, third.derivation_key);

    // Stale/wrong caller-supplied digest refuses to publish instead of poisoning the store.
    let mut wrong_deps = BTreeMap::new();
    wrong_deps.insert(
        "import:0".to_owned(),
        Sha256Hex::of_bytes(b"stale-provider"),
    );
    let req_stale = make_request(
        module,
        &consumer_name,
        consumer_source,
        profile,
        StandaloneAirDependencyEvidence::Complete(wrong_deps),
        &policy,
        config,
    );
    let stale = emit_or_load_standalone_air(&store, &req_stale).expect("stale computes uncached");
    assert!(matches!(
        stale.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::DependencyEvidenceMismatch,
            ..
        }
    ));
}

#[cfg(feature = "device")]
#[test]
fn corrupted_or_invalid_cached_section_is_rejected_and_recomputed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path().join("cache"));
    let config = Config::default().with_dev_locale_root();
    let profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let policy = policy_for_profile(&profile);
    let policy_digest = policy.compute_digest().expect("policy digest");
    let module = test_module("src/loss.fab");
    let source_digest = Sha256Hex::of_bytes(STANDALONE_RECORD_SOURCE.as_bytes());
    let (derivation_key, tier_profile) = derive_standalone_air_key(
        &module,
        &source_digest,
        "1.40.0",
        "git:0123456789abcdef",
        "balbus",
        &profile,
        &policy_digest,
        &BTreeMap::new(),
    )
    .expect("key");

    // Seed store with a valid-digest blob containing a corrupt/unsupported AIR schema section.
    let bad_doc = "+++ sexp air\n(air (schema 99))\n";
    let (bad_payload, _published) = store
        .publish_blob_bytes(bad_doc.as_bytes(), PayloadEncoding::Text)
        .expect("publish bad payload");
    let meta_record = StandaloneAirCacheRecord {
        schema_version: STANDALONE_AIR_CACHE_SCHEMA_VERSION,
        air_schema_version: air_validation::SCHEMA,
        derivation_key: derivation_key.clone(),
        policy_fingerprint_digest: policy_digest,
        source_digest: source_digest.clone(),
        dependency_digests: BTreeMap::new(),
        transform_profile: profile.clone(),
        producer_build_identity: "git:0123456789abcdef".to_owned(),
        payload_digest: bad_payload.clone(),
        admission: StandaloneAirAdmissionFacts {
            air_codec_available: true,
            standalone_boundary_checked: true,
            has_concrete_function: true,
            document_validated: true,
            section_validated: true,
        },
        diagnostics: Vec::new(),
    };
    let meta_json = meta_record.to_canonical_json().expect("meta json");
    let (meta_digest, _meta_published) = store
        .publish_blob_bytes(meta_json.as_bytes(), PayloadEncoding::Text)
        .expect("publish meta");
    let meta_module = super::metadata_module_id(&module, &profile.digest()).expect("meta module");
    let pkg_digest = compute_package_derivation_inputs_digest(&PackageDerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        package: module.package.clone(),
        producer_version: "1.40.0".to_owned(),
        edition: "balbus".to_owned(),
        manifest_digest: None,
        lockfile_digest: None,
        semantic_options: BTreeMap::new(),
        dependency_digests: BTreeMap::new(),
    })
    .expect("pkg digest");
    let manifest = GenerationManifest::build(
        module.package.clone(),
        EntryMetadata {
            entry_module: None,
            edition: "balbus".to_owned(),
            package_kind: Some("ir-cache".to_owned()),
        },
        pkg_digest,
        vec![
            ModuleArtifactRecord {
                module: module.clone(),
                display_name: Some("kernel".to_owned()),
                tier: ArtifactTier::Air,
                profile: tier_profile.clone(),
                derivation_key: derivation_key.clone(),
                payload_digest: bad_payload,
                metadata_digest: Some(meta_digest.sha256.clone()),
            },
            ModuleArtifactRecord {
                module: meta_module,
                display_name: Some(super::STANDALONE_AIR_METADATA_DISPLAY_NAME.to_owned()),
                tier: ArtifactTier::Air,
                profile: tier_profile,
                derivation_key,
                payload_digest: meta_digest,
                metadata_digest: None,
            },
        ],
        Vec::new(),
    )
    .expect("manifest");
    store
        .update_generation(&manifest, MergeConflictPolicy::PreferIncoming)
        .expect("commit bad gen");

    // Cache must reject the bad AIR section and recompute cleanly, repairing the slot.
    let req = make_request(
        module,
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile,
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let recovered = emit_or_load_standalone_air(&store, &req).expect("recover from invalid AIR");
    assert!(matches!(
        recovered.outcome,
        StandaloneAirCacheOutcome::MissAndPublished {
            reason: StandaloneAirMissReason::InvalidAirSection { .. },
            ..
        }
    ));
    let fresh = radix_module::services::emit_standalone_air_document_with_evidence(
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        config,
    )
    .expect("fresh emit");
    assert_eq!(recovered.text, fresh.text);

    // Subsequent read is now a valid hit.
    let hit = emit_or_load_standalone_air(&store, &req).expect("hit after repair");
    assert!(matches!(hit.outcome, StandaloneAirCacheOutcome::Hit { .. }));

    // Tamper directly with the stored payload blob bytes on disk (SHA-256 mismatch) and verify
    // rejection and clean recompute.
    let payload_sha = Sha256Hex::of_bytes(hit.text.as_bytes());
    let blob_path = dir
        .path()
        .join("cache")
        .join("blobs")
        .join(&payload_sha.as_str()[..2])
        .join(format!("{}.blob", payload_sha.as_str()));
    std::fs::write(&blob_path, b"+++ sexp air\ncorrupted-on-disk\n").expect("corrupt blob");
    let repaired = emit_or_load_standalone_air(&store, &req).expect("repair corrupt blob");
    assert!(matches!(
        repaired.outcome,
        StandaloneAirCacheOutcome::MissAndPublished {
            reason: StandaloneAirMissReason::CorruptPayload { .. },
            ..
        }
    ));
    assert_eq!(repaired.text, fresh.text);
    assert_eq!(repaired.payload, fresh.payload);

    // Direct section validator rejects truncated S-exprs and mixed source sections.
    assert!(matches!(
        validate_standalone_air_section("+++ sexp air\n(air (schema 1) (types\n", 1),
        Err(StandaloneAirMissReason::InvalidAirSection { .. })
    ));
    assert!(matches!(
        validate_standalone_air_section(
            "+++ sexp air\n(air (schema 1) (types) (origins) (functions) (companions))\n+++ faber\nmain {}\n",
            1
        ),
        Err(StandaloneAirMissReason::InvalidSectionFraming { .. })
    ));
}

#[cfg(feature = "device")]
#[test]
fn unsupported_inputs_and_admission_refusals_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path().join("cache"));
    let config = Config::default().with_dev_locale_root();
    let profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let policy = policy_for_profile(&profile);
    let module = test_module("src/kernel.fab");

    // 1. Package AIR stays explicitly disabled and fail-closed.
    let mut pkg_req = make_request(
        module.clone(),
        "kernel.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    pkg_req.route = StandaloneAirRoute::Package;
    assert!(emit_or_load_standalone_air(&store, &pkg_req).is_err());
    assert!(store.read_head().expect("read head").is_none());

    // 2. Unknown dependency evidence lowers normally without publishing.
    let unknown_req = make_request(
        module.clone(),
        "kernel.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Unknown {
            reason: "unresolved dynamic import".to_owned(),
        },
        &policy,
        config.clone(),
    );
    let uncached = emit_or_load_standalone_air(&store, &unknown_req).expect("uncached emit");
    assert!(matches!(
        uncached.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::InsufficientDependencyEvidence { .. },
            ..
        }
    ));
    assert!(store.read_head().expect("read head").is_none());

    // 3. Unknown producer build identity disables reuse fail-closed.
    let mut unknown_producer_policy = policy.clone();
    unknown_producer_policy.producer.build_identity = Some("unknown".to_owned());
    let unknown_prod_req = make_request(
        module.clone(),
        "kernel.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &unknown_producer_policy,
        config.clone(),
    );
    let prod_uncached =
        emit_or_load_standalone_air(&store, &unknown_prod_req).expect("unknown producer emit");
    assert!(matches!(
        prod_uncached.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::PolicyReuseDisabled(_),
            ..
        }
    ));
    assert!(store.read_head().expect("read head").is_none());

    // 4. Bypass mode lowers normally without touching store.
    let mut bypass_req = make_request(
        module.clone(),
        "kernel.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    bypass_req.control_mode = CacheControlMode::Bypass;
    let bypassed = emit_or_load_standalone_air(&store, &bypass_req).expect("bypass emit");
    assert!(matches!(
        bypassed.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::Bypassed,
            ..
        }
    ));
    assert!(store.read_head().expect("read head").is_none());

    // 5. Ordinary strict-module host refusal (E1765) stays preserved and writes nothing.
    let mixed = "@ faber lane \"air\"\nfn f(i32 x) → i32 { return x }\nmain {}\n";
    let mixed_req = make_request(
        module.clone(),
        "mixed.fab",
        mixed,
        profile,
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let err = emit_or_load_standalone_air(&store, &mixed_req)
        .expect_err("strict standalone AIR must refuse host entry");
    match err {
        StandaloneAirCacheError::EmitFailed { messages } => {
            assert_eq!(
                messages[0].split_once(':').map(|(head, _)| head),
                Some("error[E1765]")
            );
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(store.read_head().expect("read head").is_none());

    // 6. Ordinary library host-helper refusal (E1610) stays preserved and writes nothing.
    let lib_host = "+++\nlocale = \"en\"\n+++\nfn host(tf32[2] x) → tf32[2] { return x + x }\n@ faber { lane = \"air\" }\nfn selected(tf32[2] x) → tf32[2] { return host(x) }\n";
    let lib_profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let lib_policy = policy_for_profile(&lib_profile);
    let lib_req = make_mode_request(
        StandaloneAirMode::Library,
        module,
        "lib.fab",
        lib_host,
        lib_profile,
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &lib_policy,
        config,
    );
    let lib_err = emit_or_load_standalone_air(&store, &lib_req)
        .expect_err("library standalone AIR must refuse host helper dependency");
    match lib_err {
        StandaloneAirCacheError::EmitFailed { messages } => {
            assert_eq!(
                messages[0].split_once(':').map(|(head, _)| head),
                Some("error[E1610]")
            );
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(store.read_head().expect("read head").is_none());
}

#[test]
fn producer_build_identity_keys_and_validates_standalone_air() {
    let module = test_module("src/kernel.fab");
    let source_digest = Sha256Hex::of_bytes(STANDALONE_RECORD_SOURCE.as_bytes());
    let deps = BTreeMap::new();
    let profile = StandaloneAirTransformProfile::canonical(1);
    let policy_digest = policy_for_profile(&profile)
        .compute_digest()
        .expect("digest");

    let (key_a, _) = derive_standalone_air_key(
        &module,
        &source_digest,
        "1.40.0",
        "git:1111111111111111",
        "balbus",
        &profile,
        &policy_digest,
        &deps,
    )
    .expect("key a");
    let (key_b, _) = derive_standalone_air_key(
        &module,
        &source_digest,
        "1.40.0",
        "git:2222222222222222",
        "balbus",
        &profile,
        &policy_digest,
        &deps,
    )
    .expect("key b");
    assert_ne!(
        key_a, key_b,
        "different producer_build_identity must produce distinct derivation keys"
    );

    for bad_id in ["", "   ", "unknown", "UNKNOWN", "git:abc\0def"] {
        assert!(
            derive_standalone_air_key(
                &module,
                &source_digest,
                "1.40.0",
                bad_id,
                "balbus",
                &profile,
                &policy_digest,
                &deps,
            )
            .is_err(),
            "invalid producer_build_identity `{bad_id:?}` must be rejected"
        );
    }
}

#[cfg(feature = "device")]
#[test]
fn config_and_build_identity_mismatches_compute_uncached() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path().join("cache"));
    let module = test_module("src/loss.fab");
    let config = Config::default().with_dev_locale_root();
    let profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let policy = policy_for_profile(&profile);

    // Mismatched driver config flags vs transform profile (`no_fuse`).
    let mut bad_no_fuse = config.clone();
    bad_no_fuse.no_fuse = true;
    let req_no_fuse = make_request(
        module.clone(),
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        bad_no_fuse,
    );
    let res = emit_or_load_standalone_air(&store, &req_no_fuse).expect("uncached");
    assert!(matches!(
        res.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::ProfilePolicyMismatch { .. },
            ..
        }
    ));

    // Mismatched `deterministic_kernels`.
    let mut bad_det = config.clone();
    bad_det.deterministic_kernels = true;
    let req_det = make_request(
        module.clone(),
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        bad_det,
    );
    let res = emit_or_load_standalone_air(&store, &req_det).expect("uncached");
    assert!(matches!(
        res.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::ProfilePolicyMismatch { .. },
            ..
        }
    ));

    // Mismatched `deny_kernel_tiers`.
    let mut bad_safe = config.clone();
    bad_safe.deny_kernel_tiers = true;
    let req_safe = make_request(
        module.clone(),
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        bad_safe,
    );
    let res = emit_or_load_standalone_air(&store, &req_safe).expect("uncached");
    assert!(matches!(
        res.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::ProfilePolicyMismatch { .. },
            ..
        }
    ));

    // Missing or mismatched request.producer_build_identity.
    let mut missing_id_req = make_request(
        module.clone(),
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    missing_id_req.producer_build_identity = None;
    let res = emit_or_load_standalone_air(&store, &missing_id_req).expect("uncached");
    assert!(matches!(
        res.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::PolicyReuseDisabled(
                crate::ir_cache::PolicyDisableReason::UnknownProducerBuildIdentity
            ),
            ..
        }
    ));

    let mut wrong_id_req = make_request(
        module.clone(),
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    wrong_id_req.producer_build_identity = Some("git:deadbeefdeadbeef");
    let res = emit_or_load_standalone_air(&store, &wrong_id_req).expect("uncached");
    assert!(matches!(
        res.outcome,
        StandaloneAirCacheOutcome::ComputedUncached {
            reason: StandaloneAirMissReason::ProfilePolicyMismatch { .. },
            ..
        }
    ));

    let mut nul_id_req = make_request(
        module,
        "loss.fab",
        STANDALONE_RECORD_SOURCE,
        profile,
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config,
    );
    nul_id_req.producer_build_identity = Some("git:abc\0def");
    assert!(matches!(
        emit_or_load_standalone_air(&store, &nul_id_req),
        Err(StandaloneAirCacheError::InvalidProfile { .. })
    ));
    assert!(store.read_head().expect("read head").is_none());
}

#[cfg(feature = "device")]
#[test]
fn distinct_standalone_air_modules_coexist_in_shared_store() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path().join("cache"));
    let config = Config::default().with_dev_locale_root();
    let profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let policy = policy_for_profile(&profile);
    let module_a = test_module("src/mod_a.fab");
    let module_b = test_module("src/mod_b.fab");

    let req_a = make_request(
        module_a,
        "mod_a.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let req_b = make_request(
        module_b,
        "mod_b.fab",
        STANDALONE_RECORD_SOURCE,
        profile,
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config,
    );

    let first_a = emit_or_load_standalone_air(&store, &req_a).expect("emit a");
    assert!(matches!(
        first_a.outcome,
        StandaloneAirCacheOutcome::MissAndPublished { .. }
    ));

    let first_b = emit_or_load_standalone_air(&store, &req_b).expect("emit b");
    assert!(matches!(
        first_b.outcome,
        StandaloneAirCacheOutcome::MissAndPublished {
            reason: StandaloneAirMissReason::ArtifactMissing,
            ..
        }
    ));

    // Caching module B must not wipe module A from the shared store head.
    let hit_a = emit_or_load_standalone_air(&store, &req_a).expect("hit a");
    assert!(matches!(
        hit_a.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
    let hit_b = emit_or_load_standalone_air(&store, &req_b).expect("hit b");
    assert!(matches!(
        hit_b.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
}

#[cfg(feature = "device")]
#[test]
fn canonical_and_standalone_modes_share_cache_while_enforcing_admission() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path().join("cache"));
    let config = Config::default().with_dev_locale_root();
    let profile = StandaloneAirTransformProfile::for_config(&config, air_validation::SCHEMA);
    let policy = policy_for_profile(&profile);

    // 1. Admitted module published via Canonical is a direct cache Hit on StrictModule and Library.
    let admitted_mod = test_module("src/admitted.fab");
    let mut emit_calls = 0usize;
    let canon_req = make_mode_request(
        StandaloneAirMode::Canonical,
        admitted_mod.clone(),
        "admitted.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let canon_res = emit_or_load_standalone_air_with_emitter(&store, &canon_req, |r| {
        emit_calls += 1;
        super::emit_fresh_standalone_air(r)
    })
    .expect("canonical publish");
    assert_eq!(emit_calls, 1);
    assert!(matches!(
        canon_res.outcome,
        StandaloneAirCacheOutcome::MissAndPublished { .. }
    ));

    let strict_req = make_mode_request(
        StandaloneAirMode::StrictModule,
        admitted_mod.clone(),
        "admitted.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let strict_hit = emit_or_load_standalone_air_with_emitter(&store, &strict_req, |r| {
        emit_calls += 1;
        super::emit_fresh_standalone_air(r)
    })
    .expect("strict hits canonical");
    assert_eq!(
        emit_calls, 1,
        "admitted strict route must reuse canonical cache"
    );
    assert!(matches!(
        strict_hit.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
    assert_eq!(strict_hit.derivation_key, canon_res.derivation_key);
    assert_eq!(strict_hit.text, canon_res.text);

    let lib_req = make_mode_request(
        StandaloneAirMode::Library,
        admitted_mod,
        "admitted.fab",
        STANDALONE_RECORD_SOURCE,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let lib_hit = emit_or_load_standalone_air_with_emitter(&store, &lib_req, |r| {
        emit_calls += 1;
        super::emit_fresh_standalone_air(r)
    })
    .expect("library hits canonical");
    assert_eq!(
        emit_calls, 1,
        "admitted library route must reuse canonical cache"
    );
    assert!(matches!(
        lib_hit.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
    assert_eq!(lib_hit.text, canon_res.text);

    // 2. Mixed host+AIR module caches canonically and hits Library, yet StrictModule still refuses.
    let mixed_src = "+++\nlocale = \"en\"\n+++\n@ faber { lane = \"air\" }\nfn f(tf32[2] x) → f32 { return x.sum() }\nmain {}\n";
    let mixed_mod = test_module("src/mixed.fab");
    let mixed_canon = make_mode_request(
        StandaloneAirMode::Canonical,
        mixed_mod.clone(),
        "mixed.fab",
        mixed_src,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let mixed_pub = emit_or_load_standalone_air(&store, &mixed_canon).expect("mixed canonical");
    assert!(matches!(
        mixed_pub.outcome,
        StandaloneAirCacheOutcome::MissAndPublished { .. }
    ));

    let mixed_lib = make_mode_request(
        StandaloneAirMode::Library,
        mixed_mod.clone(),
        "mixed.fab",
        mixed_src,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let mixed_lib_hit = emit_or_load_standalone_air(&store, &mixed_lib).expect("mixed library hit");
    assert!(matches!(
        mixed_lib_hit.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
    assert_eq!(mixed_lib_hit.text, mixed_pub.text);

    let mixed_strict = make_mode_request(
        StandaloneAirMode::StrictModule,
        mixed_mod,
        "mixed.fab",
        mixed_src,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let err = emit_or_load_standalone_air(&store, &mixed_strict)
        .expect_err("strict route must not hit unadmitted canonical cache entry");
    match err {
        StandaloneAirCacheError::EmitFailed { messages } => {
            assert_eq!(
                messages[0].split_once(':').map(|(head, _)| head),
                Some("error[E1765]")
            );
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let mixed_canon_hit =
        emit_or_load_standalone_air(&store, &mixed_canon).expect("canonical entry preserved");
    assert!(matches!(
        mixed_canon_hit.outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));

    // 3. Empty module (zero concrete functions) caches canonically yet Library refuses it.
    let empty_src = "+++\nlocale = \"en\"\n+++\nmain {}\n";
    let empty_mod = test_module("src/empty.fab");
    let empty_canon = make_mode_request(
        StandaloneAirMode::Canonical,
        empty_mod.clone(),
        "empty.fab",
        empty_src,
        profile.clone(),
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config.clone(),
    );
    let empty_pub = emit_or_load_standalone_air(&store, &empty_canon).expect("empty canonical");
    assert!(matches!(
        empty_pub.outcome,
        StandaloneAirCacheOutcome::MissAndPublished { .. }
    ));
    let empty_lib = make_mode_request(
        StandaloneAirMode::Library,
        empty_mod,
        "empty.fab",
        empty_src,
        profile,
        StandaloneAirDependencyEvidence::Complete(BTreeMap::new()),
        &policy,
        config,
    );
    assert!(matches!(
        emit_or_load_standalone_air(&store, &empty_lib),
        Err(StandaloneAirCacheError::EmitFailed { .. })
    ));
    assert!(matches!(
        emit_or_load_standalone_air(&store, &empty_canon)
            .expect("empty canonical preserved")
            .outcome,
        StandaloneAirCacheOutcome::Hit { .. }
    ));
}
