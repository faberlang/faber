use std::collections::BTreeMap;

use super::{
    ArtifactTier, DerivationInputs, DerivationKey, EntryMetadata, GenerationId, GenerationManifest,
    HirInitMode, LogicalModuleId, ModuleArtifactRecord, PackageDerivationInputs, PackageInstanceId,
    PackageLinkKind, PackageLinkRecord, PayloadDigest, PayloadEncoding, ProviderCarriageMode,
    STORE_RELATIVE_ROOT, STORE_SCHEMA_VERSION, Sha256Hex, StoreContractError, TierPolicy,
    TierProfile, compute_package_derivation_inputs_digest, normalize_source_path,
};

fn app_package() -> PackageInstanceId {
    PackageInstanceId::new("sample_app", "0.1.0", "root").expect("valid app package")
}

fn provider_package(source_id: &str) -> PackageInstanceId {
    PackageInstanceId::new("norma", "1.0.0", source_id).expect("valid provider package")
}

fn hir_profile(
    schema_version: u32,
    carriage: ProviderCarriageMode,
    host_float_widen: bool,
    init_mode: HirInitMode,
) -> TierProfile {
    TierProfile {
        schema_version,
        provider_carriage: carriage,
        policy: TierPolicy::Hir {
            host_float_widen,
            init_mode,
        },
    }
}

fn mir_profile(
    device_kernels: bool,
    infer_kernel_helpers: bool,
    range_guard_i64_edges: bool,
) -> TierProfile {
    TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Mir {
            device_kernels,
            infer_kernel_helpers,
            range_guard_i64_edges,
        },
    }
}

fn sample_manifest_inputs() -> (
    PackageInstanceId,
    EntryMetadata,
    Sha256Hex,
    Vec<ModuleArtifactRecord>,
    Vec<PackageLinkRecord>,
) {
    let app = app_package();
    let norma = provider_package("builtin:norma");
    let main_mod = LogicalModuleId::new(app.clone(), "src/main.fab").expect("main");
    let util_a = LogicalModuleId::new(app.clone(), "src/a/util.fab").expect("util_a");
    let util_b = LogicalModuleId::new(app.clone(), "src/b/util.fab").expect("util_b");
    let io_mod = LogicalModuleId::new(norma, "lib/norma/io.fab").expect("io");

    let mut semantic_options = BTreeMap::new();
    semantic_options.insert("deterministic_kernels".to_owned(), "true".to_owned());
    semantic_options.insert("complexity_budget".to_owned(), "none".to_owned());

    let mut dep_digests = BTreeMap::new();
    dep_digests.insert(
        "norma:io".to_owned(),
        Sha256Hex::of_bytes(b"norma-io-iface"),
    );
    dep_digests.insert(
        "local:a/util".to_owned(),
        Sha256Hex::of_bytes(b"util-a-src"),
    );

    let pkg_inputs = PackageDerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        package: app.clone(),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        manifest_digest: Some(Sha256Hex::of_bytes(b"[package]\nname = \"sample_app\"\n")),
        lockfile_digest: None,
        semantic_options: semantic_options.clone(),
        dependency_digests: dep_digests.clone(),
    };
    let inputs_digest =
        compute_package_derivation_inputs_digest(&pkg_inputs).expect("package inputs digest");

    let main_hir_profile = hir_profile(
        1,
        ProviderCarriageMode::IncludeCarried,
        false,
        HirInitMode::Eager,
    );
    let main_hir_key = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: main_mod.clone(),
        tier: ArtifactTier::Hir,
        profile: main_hir_profile.clone(),
        source_digest: Sha256Hex::of_bytes(b"main {}"),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options: semantic_options.clone(),
        dependency_digests: dep_digests.clone(),
        upstream_derivation: None,
    })
    .expect("main hir derivation");

    let main_mir_prof = mir_profile(false, true, true);
    let main_mir_key = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: main_mod.clone(),
        tier: ArtifactTier::Mir,
        profile: main_mir_prof.clone(),
        source_digest: Sha256Hex::of_bytes(b"main {}"),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options,
        dependency_digests: dep_digests,
        upstream_derivation: Some(main_hir_key.clone()),
    })
    .expect("main mir derivation");

    let util_a_profile = hir_profile(
        1,
        ProviderCarriageMode::OmitCarried,
        false,
        HirInitMode::DeferredImportedPraefixum,
    );
    let util_a_key = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: util_a.clone(),
        tier: ArtifactTier::Hir,
        profile: util_a_profile.clone(),
        source_digest: Sha256Hex::of_bytes(b"functio a() { redde 1 }"),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options: BTreeMap::new(),
        dependency_digests: BTreeMap::new(),
        upstream_derivation: None,
    })
    .expect("util_a key");

    let util_b_profile = hir_profile(
        1,
        ProviderCarriageMode::OmitCarried,
        true,
        HirInitMode::KeepAuthoredConstants,
    );
    let util_b_key = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: util_b.clone(),
        tier: ArtifactTier::Hir,
        profile: util_b_profile.clone(),
        source_digest: Sha256Hex::of_bytes(b"functio b() { redde 2 }"),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options: BTreeMap::new(),
        dependency_digests: BTreeMap::new(),
        upstream_derivation: None,
    })
    .expect("util_b key");

    let artifacts = vec![
        ModuleArtifactRecord {
            module: main_mod.clone(),
            display_name: Some("main".to_owned()),
            tier: ArtifactTier::Hir,
            profile: main_hir_profile,
            derivation_key: main_hir_key,
            payload_digest: PayloadDigest::compute(b"(hir main)", PayloadEncoding::Text),
            metadata_digest: Some(Sha256Hex::of_bytes(b"admitted")),
        },
        ModuleArtifactRecord {
            module: main_mod.clone(),
            display_name: Some("main".to_owned()),
            tier: ArtifactTier::Mir,
            profile: main_mir_prof,
            derivation_key: main_mir_key,
            payload_digest: PayloadDigest::compute(b"(mir main)", PayloadEncoding::CompactText),
            metadata_digest: None,
        },
        ModuleArtifactRecord {
            module: util_a.clone(),
            display_name: Some("util".to_owned()),
            tier: ArtifactTier::Hir,
            profile: util_a_profile,
            derivation_key: util_a_key,
            payload_digest: PayloadDigest::compute(b"(hir a)", PayloadEncoding::Text),
            metadata_digest: None,
        },
        ModuleArtifactRecord {
            module: util_b.clone(),
            display_name: Some("util".to_owned()),
            tier: ArtifactTier::Hir,
            profile: util_b_profile,
            derivation_key: util_b_key,
            payload_digest: PayloadDigest::compute(b"\x01\x02\x03", PayloadEncoding::Bfab),
            metadata_digest: None,
        },
    ];

    let links = vec![
        PackageLinkRecord {
            from_module: main_mod.clone(),
            binding: "util_a".to_owned(),
            target_module: util_a,
            kind: PackageLinkKind::Local,
        },
        PackageLinkRecord {
            from_module: main_mod.clone(),
            binding: "util_b".to_owned(),
            target_module: util_b,
            kind: PackageLinkKind::Local,
        },
        PackageLinkRecord {
            from_module: main_mod.clone(),
            binding: "io".to_owned(),
            target_module: io_mod,
            kind: PackageLinkKind::Library,
        },
    ];

    let entry = EntryMetadata {
        entry_module: Some(main_mod),
        edition: "balbus".to_owned(),
        package_kind: Some("bin".to_owned()),
    };

    (app, entry, inputs_digest, artifacts, links)
}

#[test]
fn store_constants_match_v1_contract() {
    assert_eq!(STORE_SCHEMA_VERSION, 1);
    assert_eq!(STORE_RELATIVE_ROOT, "target/faber/ir/v1");
}

#[test]
fn generation_manifest_round_trips_and_is_order_independent() {
    let (pkg, entry, inputs_digest, artifacts, links) = sample_manifest_inputs();
    let canonical = GenerationManifest::build(
        pkg.clone(),
        entry.clone(),
        inputs_digest.clone(),
        artifacts.clone(),
        links.clone(),
    )
    .expect("build canonical manifest");
    let json = canonical
        .to_canonical_json()
        .expect("encode canonical json");

    let mut reversed_artifacts = artifacts.clone();
    reversed_artifacts.reverse();
    let mut reversed_links = links.clone();
    reversed_links.reverse();

    let from_reversed = GenerationManifest::build(
        pkg.clone(),
        entry.clone(),
        inputs_digest.clone(),
        reversed_artifacts,
        reversed_links,
    )
    .expect("build from reversed");
    assert_eq!(from_reversed.generation_id, canonical.generation_id);
    assert_eq!(
        from_reversed.to_canonical_json().expect("encode reversed"),
        json
    );

    let shuffled_artifacts = vec![
        artifacts[2].clone(),
        artifacts[0].clone(),
        artifacts[3].clone(),
        artifacts[1].clone(),
    ];
    let shuffled_links = vec![links[1].clone(), links[2].clone(), links[0].clone()];
    let from_shuffled = GenerationManifest::build(
        pkg,
        entry,
        inputs_digest,
        shuffled_artifacts,
        shuffled_links,
    )
    .expect("build from shuffled");
    assert_eq!(
        from_shuffled.to_canonical_json().expect("encode shuffled"),
        json
    );

    let decoded = GenerationManifest::from_canonical_json(&json).expect("decode canonical json");
    assert_eq!(decoded, canonical);
    decoded
        .verify_generation_id()
        .expect("verify generation id");
}

#[test]
fn derivation_key_is_independent_of_map_insertion_order() {
    let module = LogicalModuleId::new(app_package(), "src/main.fab").expect("module");
    let profile = mir_profile(true, true, false);
    let source_digest = Sha256Hex::of_bytes(b"main {}");

    let mut opts_a = BTreeMap::new();
    opts_a.insert("alpha".to_owned(), "1".to_owned());
    opts_a.insert("beta".to_owned(), "2".to_owned());
    opts_a.insert("gamma".to_owned(), "3".to_owned());

    let mut opts_b = BTreeMap::new();
    opts_b.insert("gamma".to_owned(), "3".to_owned());
    opts_b.insert("alpha".to_owned(), "1".to_owned());
    opts_b.insert("beta".to_owned(), "2".to_owned());

    let mut deps_a = BTreeMap::new();
    deps_a.insert("z_dep".to_owned(), Sha256Hex::of_bytes(b"z"));
    deps_a.insert("a_dep".to_owned(), Sha256Hex::of_bytes(b"a"));

    let mut deps_b = BTreeMap::new();
    deps_b.insert("a_dep".to_owned(), Sha256Hex::of_bytes(b"a"));
    deps_b.insert("z_dep".to_owned(), Sha256Hex::of_bytes(b"z"));

    let key_a = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: module.clone(),
        tier: ArtifactTier::Mir,
        profile: profile.clone(),
        source_digest: source_digest.clone(),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options: opts_a,
        dependency_digests: deps_a,
        upstream_derivation: None,
    })
    .expect("key_a");

    let key_b = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module,
        tier: ArtifactTier::Mir,
        profile,
        source_digest,
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options: opts_b,
        dependency_digests: deps_b,
        upstream_derivation: None,
    })
    .expect("key_b");

    assert_eq!(key_a, key_b);
}

#[test]
fn changing_profile_with_constant_content_changes_derivation_key() {
    let module = LogicalModuleId::new(app_package(), "src/kernel.fab").expect("module");
    let source_digest = Sha256Hex::of_bytes(b"functio k() { redde 0 }");

    let derive = |profile: TierProfile| {
        DerivationKey::derive(&DerivationInputs {
            store_schema_version: STORE_SCHEMA_VERSION,
            module: module.clone(),
            tier: profile.tier(),
            profile,
            source_digest: source_digest.clone(),
            producer_version: "faber-0.1.0".to_owned(),
            edition: "balbus".to_owned(),
            semantic_options: BTreeMap::new(),
            dependency_digests: BTreeMap::new(),
            upstream_derivation: None,
        })
        .expect("derive")
    };

    // HIR: schema, carriage, widening, init-mode all produce distinct keys.
    let hir_base = derive(hir_profile(
        1,
        ProviderCarriageMode::IncludeCarried,
        false,
        HirInitMode::Eager,
    ));
    let hir_v2 = derive(hir_profile(
        2,
        ProviderCarriageMode::IncludeCarried,
        false,
        HirInitMode::Eager,
    ));
    let hir_omit = derive(hir_profile(
        1,
        ProviderCarriageMode::OmitCarried,
        false,
        HirInitMode::Eager,
    ));
    let hir_widen = derive(hir_profile(
        1,
        ProviderCarriageMode::IncludeCarried,
        true,
        HirInitMode::Eager,
    ));
    let hir_deferred = derive(hir_profile(
        1,
        ProviderCarriageMode::IncludeCarried,
        false,
        HirInitMode::DeferredImportedPraefixum,
    ));
    let hir_keep_const = derive(hir_profile(
        1,
        ProviderCarriageMode::IncludeCarried,
        false,
        HirInitMode::KeepAuthoredConstants,
    ));

    let hir_keys = [
        hir_base,
        hir_v2,
        hir_omit,
        hir_widen,
        hir_deferred,
        hir_keep_const,
    ];
    for i in 0..hir_keys.len() {
        for j in (i + 1)..hir_keys.len() {
            assert_ne!(hir_keys[i], hir_keys[j], "HIR keys {i} and {j} must differ");
        }
    }

    // MIR: device, helpers, range guard flags all produce distinct keys.
    let mir_base = derive(mir_profile(false, false, false));
    let mir_dev = derive(mir_profile(true, false, false));
    let mir_helpers = derive(mir_profile(false, true, false));
    let mir_guard = derive(mir_profile(false, false, true));
    assert_ne!(mir_base, mir_dev);
    assert_ne!(mir_base, mir_helpers);
    assert_ne!(mir_base, mir_guard);
    assert_ne!(mir_dev, mir_helpers);

    // IFACE, AIR, LIR, KIR profiles are all distinct from one another and across policy strings.
    let iface_a = derive(TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Iface {
            include_locale_metadata: false,
        },
    });
    let iface_b = derive(TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Iface {
            include_locale_metadata: true,
        },
    });
    let air_a = derive(TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Air {
            transform_profile: "canonical".to_owned(),
        },
    });
    let air_b = derive(TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Air {
            transform_profile: "differentiated".to_owned(),
        },
    });
    let lir_a = derive(TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Lir {
            host_profile: "clif-host".to_owned(),
        },
    });
    let kir_logical = derive(TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Kir {
            kir_profile: "logical".to_owned(),
        },
    });
    let kir_metal = derive(TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::NotApplicable,
        policy: TierPolicy::Kir {
            kir_profile: "metal".to_owned(),
        },
    });

    assert_ne!(iface_a, iface_b);
    assert_ne!(air_a, air_b);
    assert_ne!(kir_logical, kir_metal);
    assert_ne!(air_a, lir_a);
    assert_ne!(lir_a, kir_logical);
}

#[test]
fn changing_content_with_constant_source_path_changes_payload_digest() {
    let module = LogicalModuleId::new(app_package(), "src/main.fab").expect("module");
    let profile = hir_profile(
        1,
        ProviderCarriageMode::IncludeCarried,
        false,
        HirInitMode::Eager,
    );
    let shared_key = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: module.clone(),
        tier: ArtifactTier::Hir,
        profile: profile.clone(),
        source_digest: Sha256Hex::of_bytes(b"main {}"),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options: BTreeMap::new(),
        dependency_digests: BTreeMap::new(),
        upstream_derivation: None,
    })
    .expect("derivation key");

    let digest_a = PayloadDigest::compute(b"(hir v1 payload-a)", PayloadEncoding::Text);
    let digest_b = PayloadDigest::compute(b"(hir v1 payload-b)", PayloadEncoding::Text);
    let digest_compact =
        PayloadDigest::compute(b"(hir v1 payload-a)", PayloadEncoding::CompactText);
    let digest_bfab = PayloadDigest::compute(b"(hir v1 payload-a)", PayloadEncoding::Bfab);

    assert_ne!(digest_a.sha256, digest_b.sha256);
    assert_ne!(digest_a, digest_b);
    assert_ne!(digest_a, digest_compact);
    assert_ne!(digest_a, digest_bfab);
    assert_eq!(digest_a.byte_len, b"(hir v1 payload-a)".len() as u64);

    let rec_a = ModuleArtifactRecord {
        module: module.clone(),
        display_name: Some("main".to_owned()),
        tier: ArtifactTier::Hir,
        profile: profile.clone(),
        derivation_key: shared_key.clone(),
        payload_digest: digest_a,
        metadata_digest: None,
    };
    let rec_b = ModuleArtifactRecord {
        module,
        display_name: Some("main".to_owned()),
        tier: ArtifactTier::Hir,
        profile,
        derivation_key: shared_key,
        payload_digest: digest_b,
        metadata_digest: None,
    };
    assert_eq!(rec_a.derivation_key, rec_b.derivation_key);
    assert_ne!(rec_a.payload_digest, rec_b.payload_digest);
    assert_eq!(rec_a.payload_len(), 18);
}

#[test]
fn same_basename_modules_and_distinct_provider_instances_never_alias() {
    let app = app_package();
    let mod_a = LogicalModuleId::new(app.clone(), "src/a/util.fab").expect("mod_a");
    let mod_b = LogicalModuleId::new(app.clone(), "src/b/util.fab").expect("mod_b");
    assert_ne!(mod_a, mod_b);

    let provider_builtin = provider_package("builtin:norma");
    let provider_override = provider_package("path:vendor/norma");
    assert_ne!(provider_builtin, provider_override);

    let io_builtin =
        LogicalModuleId::new(provider_builtin, "lib/norma/io.fab").expect("io_builtin");
    let io_override =
        LogicalModuleId::new(provider_override, "lib/norma/io.fab").expect("io_override");
    assert_ne!(io_builtin, io_override);

    // Same `(module, tier)` with two different profiles coexist cleanly in one manifest.
    let profile_inc = hir_profile(
        1,
        ProviderCarriageMode::IncludeCarried,
        false,
        HirInitMode::Eager,
    );
    let profile_omit = hir_profile(
        1,
        ProviderCarriageMode::OmitCarried,
        false,
        HirInitMode::Eager,
    );
    let key_inc = DerivationKey::parse("k", "a".repeat(64)).expect("key");
    let key_omit = DerivationKey::parse("k", "b".repeat(64)).expect("key");
    let payload = PayloadDigest::compute(b"hir", PayloadEncoding::Text);

    let manifest = GenerationManifest::build(
        app.clone(),
        EntryMetadata {
            entry_module: Some(mod_a.clone()),
            edition: "balbus".to_owned(),
            package_kind: None,
        },
        Sha256Hex::of_bytes(b"pkg"),
        vec![
            ModuleArtifactRecord {
                module: mod_a.clone(),
                display_name: Some("util".to_owned()),
                tier: ArtifactTier::Hir,
                profile: profile_inc,
                derivation_key: key_inc.clone(),
                payload_digest: payload.clone(),
                metadata_digest: None,
            },
            ModuleArtifactRecord {
                module: mod_a.clone(),
                display_name: Some("util".to_owned()),
                tier: ArtifactTier::Hir,
                profile: profile_omit.clone(),
                derivation_key: key_omit.clone(),
                payload_digest: payload.clone(),
                metadata_digest: None,
            },
            ModuleArtifactRecord {
                module: mod_b,
                display_name: Some("util".to_owned()),
                tier: ArtifactTier::Hir,
                profile: profile_omit.clone(),
                derivation_key: key_omit.clone(),
                payload_digest: payload.clone(),
                metadata_digest: None,
            },
            ModuleArtifactRecord {
                module: io_builtin,
                display_name: Some("io".to_owned()),
                tier: ArtifactTier::Hir,
                profile: profile_omit.clone(),
                derivation_key: key_omit.clone(),
                payload_digest: payload.clone(),
                metadata_digest: None,
            },
            ModuleArtifactRecord {
                module: io_override,
                display_name: Some("io".to_owned()),
                tier: ArtifactTier::Hir,
                profile: profile_omit,
                derivation_key: key_omit,
                payload_digest: payload,
                metadata_digest: None,
            },
        ],
        Vec::new(),
    )
    .expect("distinct modules, providers, and profiles must all coexist");
    assert_eq!(manifest.artifacts.len(), 5);
}

#[test]
fn schema_version_mismatches_are_refused_with_typed_errors() {
    // Future schema version with completely different fields must still return UnsupportedSchemaVersion.
    let future_json = r#"{"schema_version":2,"future_field":"ignored"}"#;
    assert_eq!(
        GenerationManifest::from_canonical_json(future_json),
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: 2,
            expected: STORE_SCHEMA_VERSION,
        })
    );

    let zero_json = r#"{"schema_version":0}"#;
    assert_eq!(
        GenerationManifest::from_canonical_json(zero_json),
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: 0,
            expected: STORE_SCHEMA_VERSION,
        })
    );

    let missing_json = r#"{"generation_id":"abc"}"#;
    assert_eq!(
        GenerationManifest::from_canonical_json(missing_json),
        Err(StoreContractError::MissingSchemaVersion)
    );

    let string_version_json = r#"{"schema_version":"1"}"#;
    assert!(matches!(
        GenerationManifest::from_canonical_json(string_version_json),
        Err(StoreContractError::InvalidSchemaVersion { .. })
    ));

    let module = LogicalModuleId::new(app_package(), "src/main.fab").expect("module");
    let bad_derivation = DerivationKey::derive(&DerivationInputs {
        store_schema_version: 9,
        module,
        tier: ArtifactTier::Hir,
        profile: hir_profile(
            1,
            ProviderCarriageMode::IncludeCarried,
            false,
            HirInitMode::Eager,
        ),
        source_digest: Sha256Hex::of_bytes(b"main {}"),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        semantic_options: BTreeMap::new(),
        dependency_digests: BTreeMap::new(),
        upstream_derivation: None,
    });
    assert_eq!(
        bad_derivation,
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: 9,
            expected: STORE_SCHEMA_VERSION,
        })
    );

    let bad_pkg_inputs = compute_package_derivation_inputs_digest(&PackageDerivationInputs {
        store_schema_version: 3,
        package: app_package(),
        producer_version: "faber-0.1.0".to_owned(),
        edition: "balbus".to_owned(),
        manifest_digest: None,
        lockfile_digest: None,
        semantic_options: BTreeMap::new(),
        dependency_digests: BTreeMap::new(),
    });
    assert_eq!(
        bad_pkg_inputs,
        Err(StoreContractError::UnsupportedSchemaVersion {
            found: 3,
            expected: STORE_SCHEMA_VERSION,
        })
    );
}

#[test]
fn invalid_paths_digests_ordering_duplicates_and_links_are_refused() {
    assert_eq!(
        normalize_source_path("src\\a\\./sub/../util.fab").expect("normalize"),
        "src/a/util.fab"
    );
    for bad in [
        "",
        "/",
        "/abs/a.fab",
        "../escape.fab",
        "src/../../x.fab",
        ".",
    ] {
        assert!(
            matches!(
                normalize_source_path(bad),
                Err(StoreContractError::UnnormalizedPath { .. })
            ),
            "expected refusal for `{bad}`"
        );
    }

    assert!(matches!(
        LogicalModuleId::new(app_package(), "src/./main.fab"),
        Err(StoreContractError::UnnormalizedPath { .. })
    ));
    assert!(matches!(
        LogicalModuleId::new(app_package(), "src\\main.fab"),
        Err(StoreContractError::UnnormalizedPath { .. })
    ));

    assert!(matches!(
        Sha256Hex::parse("test", "ABCD".repeat(16)),
        Err(StoreContractError::InvalidDigest { .. })
    ));
    assert!(matches!(
        Sha256Hex::parse("test", "deadbeef"),
        Err(StoreContractError::InvalidDigest { .. })
    ));

    let (pkg, entry, inputs_digest, artifacts, links) = sample_manifest_inputs();

    // Duplicate artifact slot refused.
    let mut dup_artifacts = artifacts.clone();
    dup_artifacts.push(artifacts[0].clone());
    assert!(matches!(
        GenerationManifest::build(
            pkg.clone(),
            entry.clone(),
            inputs_digest.clone(),
            dup_artifacts,
            links.clone()
        ),
        Err(StoreContractError::DuplicateArtifact { .. })
    ));

    // Duplicate link slot refused.
    let mut dup_links = links.clone();
    dup_links.push(links[0].clone());
    assert!(matches!(
        GenerationManifest::build(
            pkg.clone(),
            entry.clone(),
            inputs_digest.clone(),
            artifacts.clone(),
            dup_links
        ),
        Err(StoreContractError::DuplicateLink { .. })
    ));

    // Tier/profile mismatch refused.
    let mut mismatched_artifacts = artifacts.clone();
    mismatched_artifacts[0].tier = ArtifactTier::Mir;
    assert!(matches!(
        GenerationManifest::build(
            pkg.clone(),
            entry.clone(),
            inputs_digest.clone(),
            mismatched_artifacts,
            links.clone()
        ),
        Err(StoreContractError::TierProfileMismatch {
            tier: ArtifactTier::Mir,
            profile_tier: ArtifactTier::Hir,
        })
    ));

    // Local link targeting a foreign package instance refused.
    let mut bad_local_link = links.clone();
    bad_local_link[0].target_module =
        LogicalModuleId::new(provider_package("builtin:norma"), "lib/norma/io.fab").expect("io");
    assert!(matches!(
        GenerationManifest::build(
            pkg.clone(),
            entry.clone(),
            inputs_digest.clone(),
            artifacts.clone(),
            bad_local_link
        ),
        Err(StoreContractError::InvalidLink { .. })
    ));

    // Library link targeting the same package instance refused.
    let mut bad_lib_link = links.clone();
    bad_lib_link[2].target_module =
        LogicalModuleId::new(pkg.clone(), "src/a/util.fab").expect("local util");
    assert!(matches!(
        GenerationManifest::build(
            pkg.clone(),
            entry.clone(),
            inputs_digest.clone(),
            artifacts.clone(),
            bad_lib_link
        ),
        Err(StoreContractError::InvalidLink { .. })
    ));

    // Decoding an unsorted artifact table is refused.
    let mut canonical =
        GenerationManifest::build(pkg, entry, inputs_digest, artifacts, links).expect("canonical");
    canonical.artifacts.swap(0, 1);
    let unsorted_json = serde_json::to_string(&canonical).expect("raw json");
    assert_eq!(
        GenerationManifest::from_canonical_json(&unsorted_json),
        Err(StoreContractError::UnsortedArtifacts)
    );

    // Tampered generation_id is detected by verify_generation_id.
    canonical.artifacts.swap(0, 1);
    canonical.generation_id =
        GenerationId::parse("generation_id", "0".repeat(64)).expect("zero id");
    assert!(matches!(
        canonical.verify_generation_id(),
        Err(StoreContractError::InvalidManifest { .. })
    ));

    // Unknown JSON field in v1 manifest is refused.
    let mut value: serde_json::Value =
        serde_json::from_str(&canonical.to_canonical_json().expect("json")).expect("value");
    value
        .as_object_mut()
        .expect("object")
        .insert("unexpected".to_owned(), serde_json::json!(true));
    assert!(matches!(
        GenerationManifest::from_canonical_json(&value.to_string()),
        Err(StoreContractError::InvalidEncoding { .. })
    ));
}

#[test]
fn pinned_golden_canonical_json_and_derivation_key_fixture() {
    let (pkg, entry, inputs_digest, artifacts, links) = sample_manifest_inputs();
    let manifest =
        GenerationManifest::build(pkg, entry, inputs_digest, artifacts, links).expect("manifest");
    let json = manifest.to_canonical_json().expect("canonical json");

    let expected_derivation_key = manifest.artifacts[0].derivation_key.as_str();
    assert_eq!(
        expected_derivation_key,
        "723ff9bc5ea9f37d9dbe25f2b9cfd416b6994bab4176c4e30e1d7ec65e10fe94"
    );
    const GOLDEN_MANIFEST_JSON: &str = concat!(
        r#"{"schema_version":1,"#,
        r#""generation_id":"703369b1c8c4f26add6ed9b2f3eaa6111054948160eac92d3c9dbc8dede8a5f0","#,
        r#""package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"#,
        r#""entry":{"entry_module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/main.fab"},"edition":"balbus","package_kind":"bin"},"#,
        r#""derivation_inputs_digest":"e080504670d44a80cde89f35798632e2f14c679c66353f8816c7a4a55faddad6","#,
        r#""artifacts":["#,
        r#"{"module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/a/util.fab"},"display_name":"util","tier":"hir","profile":{"schema_version":1,"provider_carriage":"omit_carried","policy":{"kind":"hir","host_float_widen":false,"init_mode":"deferred_imported_praefixum"}},"derivation_key":"723ff9bc5ea9f37d9dbe25f2b9cfd416b6994bab4176c4e30e1d7ec65e10fe94","payload_digest":{"sha256":"b7a7dbd0fcac253c9223b2e957478af0cfe41022e6b817578b22cbb9f4465701","byte_len":7,"encoding":"text"}},"#,
        r#"{"module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/b/util.fab"},"display_name":"util","tier":"hir","profile":{"schema_version":1,"provider_carriage":"omit_carried","policy":{"kind":"hir","host_float_widen":true,"init_mode":"keep_authored_constants"}},"derivation_key":"8a0928e1323d5fe1deb79bafea105dc8d46882784116e5f35ec366ffa39ba1a9","payload_digest":{"sha256":"039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81","byte_len":3,"encoding":"bfab"}},"#,
        r#"{"module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/main.fab"},"display_name":"main","tier":"hir","profile":{"schema_version":1,"provider_carriage":"include_carried","policy":{"kind":"hir","host_float_widen":false,"init_mode":"eager"}},"derivation_key":"02fab06aa815d39704fa461df8dc0f7326417015693c383d8395ae2afcbe3b37","payload_digest":{"sha256":"4c25e2336a99ca2263e434f2b2d259c838fd6586452f9f57f22cdc84a9fd0fca","byte_len":10,"encoding":"text"},"metadata_digest":"52563f898870e6ce7817b3ffbd430df2104719a74fc408cbe24eb9f481078ce4"},"#,
        r#"{"module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/main.fab"},"display_name":"main","tier":"mir","profile":{"schema_version":1,"provider_carriage":"not_applicable","policy":{"kind":"mir","device_kernels":false,"infer_kernel_helpers":true,"range_guard_i64_edges":true}},"derivation_key":"cf52171026f031125b7948a440dc45d321cae5ce9ccade8ff346c5dc7ec1dedd","payload_digest":{"sha256":"f1805febffe29da23f13c2c13b852a2400611825c7e3fda2eb418cd609ff46ae","byte_len":10,"encoding":"compact-text"}}"#,
        r#"],"#,
        r#""links":["#,
        r#"{"from_module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/main.fab"},"binding":"io","target_module":{"package":{"name":"norma","version":"1.0.0","source_id":"builtin:norma"},"source_path":"lib/norma/io.fab"},"kind":"library"},"#,
        r#"{"from_module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/main.fab"},"binding":"util_a","target_module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/a/util.fab"},"kind":"local"},"#,
        r#"{"from_module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/main.fab"},"binding":"util_b","target_module":{"package":{"name":"sample_app","version":"0.1.0","source_id":"root"},"source_path":"src/b/util.fab"},"kind":"local"}"#,
        r#"]}"#,
    );
    assert_eq!(json, GOLDEN_MANIFEST_JSON);
    let reparsed = GenerationManifest::from_canonical_json(GOLDEN_MANIFEST_JSON)
        .expect("golden fixture must decode");
    assert_eq!(reparsed, manifest);
}
