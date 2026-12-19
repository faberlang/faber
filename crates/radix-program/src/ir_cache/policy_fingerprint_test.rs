use std::collections::{BTreeMap, BTreeSet};

use radix_module::driver::DiagnosticPolicy;
use radix_module::locale::{LocalePack, workspace_locale_pack_path};

use super::{
    CommandMode, DiagnosticCapPolicy, DiagnosticLevelPolicy, DiagnosticPolicyRule,
    EffectivePolicyFingerprint, ModeAndLintPolicy, POLICY_FINGERPRINT_SCHEMA_VERSION,
    PolicyDisableReason, PolicyFingerprintError, ProducerIdentity, ReaderPackFingerprint,
    ReuseEligibility, SourcePolicyInputs, TargetPolicyInputs, TierLoweringPolicy,
    reader_pack_rows_digest,
};
use crate::ir_cache::{HirInitMode, ProviderCarriageMode, Sha256Hex, TierPolicy, TierProfile};

fn baseline() -> EffectivePolicyFingerprint {
    let mut features = BTreeSet::new();
    features.insert("hir-fhir".to_owned());
    features.insert("mir-clif".to_owned());

    let mut frontmatter = BTreeMap::new();
    frontmatter.insert("locale".to_owned(), "en".to_owned());
    frontmatter.insert("safe".to_owned(), "false".to_owned());

    let mut lint_bindings = BTreeMap::new();
    lint_bindings.insert(
        "gpu:shader.vertex".to_owned(),
        BTreeSet::from(["vertex".to_owned(), "vs".to_owned()]),
    );

    let mut embedded_inputs = BTreeMap::new();
    embedded_inputs.insert("assets/config.txt".to_owned(), Sha256Hex::of_bytes(b"v1"));

    let mut extra_lowering = BTreeMap::new();
    extra_lowering.insert("opt_level".to_owned(), "2".to_owned());

    let mut target_knobs = BTreeMap::new();
    target_knobs.insert("host_environment".to_owned(), "process".to_owned());
    target_knobs.insert("host_worker_count".to_owned(), "auto".to_owned());

    let mut function_bindings = BTreeMap::new();
    function_bindings.insert("norma:math.sin".to_owned(), "sinf".to_owned());

    EffectivePolicyFingerprint {
        schema_version: POLICY_FINGERPRINT_SCHEMA_VERSION,
        producer: ProducerIdentity {
            compiler_version: "1.34.0".to_owned(),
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
            frontmatter,
        },
        mode: ModeAndLintPolicy {
            command_mode: CommandMode::Build,
            is_test_section: false,
            self_test_import: None,
            deny_warnings: false,
            deny_deprecated: false,
            rules: vec![DiagnosticPolicyRule {
                selector: "deprecated".to_owned(),
                level: DiagnosticLevelPolicy::Warn,
            }],
            cap: DiagnosticCapPolicy::None,
            complexity_budget: None,
            kernel_complexity_budget: None,
            header_comment_budget: None,
            lint_annotation_bindings: lint_bindings,
        },
        embedded_inputs,
        tier_lowering: TierLoweringPolicy {
            profile: TierProfile {
                schema_version: 1,
                provider_carriage: ProviderCarriageMode::IncludeCarried,
                policy: TierPolicy::Hir {
                    host_float_widen: false,
                    init_mode: HirInitMode::Eager,
                },
            },
            wire_shape_digest: Sha256Hex::of_bytes(b"hir-wire-v1"),
            omit_mir_edge_guard: false,
            deny_kernel_tiers: false,
            deterministic_kernels: false,
            providers_none: false,
            no_fuse: false,
            preserve_imported_param_access_markers: true,
            allow_bodyless_functions: false,
            cross_module_numeric_specialize: "refuse_and_prune".to_owned(),
            device_mode: "explicit".to_owned(),
            kernel_lowering: "device".to_owned(),
            stream_chunk_bytes: None,
            extra_lowering_switches: extra_lowering,
        },
        target: TargetPolicyInputs {
            target_identity: "hir-fhir".to_owned(),
            target_explicit: true,
            plugin_compatibility: None,
            target_knobs,
            function_bindings,
            type_bindings: BTreeMap::new(),
            annotation_bindings: BTreeMap::new(),
            target_bindings_explicit: false,
        },
        untracked_inputs_observed: false,
        untracked_inputs_detail: None,
    }
}

fn digest(fp: &EffectivePolicyFingerprint) -> Sha256Hex {
    fp.compute_digest().expect("expected enabled digest")
}

#[test]
fn equivalent_inputs_produce_identical_digest_regardless_of_insertion_order() {
    let base = baseline();
    let mut reordered = baseline();

    reordered.producer.features = BTreeSet::new();
    reordered.producer.features.insert("mir-clif".to_owned());
    reordered.producer.features.insert("hir-fhir".to_owned());

    reordered.source.frontmatter = BTreeMap::new();
    reordered
        .source
        .frontmatter
        .insert("safe".to_owned(), "false".to_owned());
    reordered
        .source
        .frontmatter
        .insert("locale".to_owned(), "en".to_owned());

    reordered.mode.lint_annotation_bindings = BTreeMap::new();
    let mut spellings = BTreeSet::new();
    spellings.insert("vs".to_owned());
    spellings.insert("vertex".to_owned());
    reordered
        .mode
        .lint_annotation_bindings
        .insert("gpu:shader.vertex".to_owned(), spellings);

    reordered.target.target_knobs = BTreeMap::new();
    reordered
        .target
        .target_knobs
        .insert("host_worker_count".to_owned(), "auto".to_owned());
    reordered
        .target
        .target_knobs
        .insert("host_environment".to_owned(), "process".to_owned());

    let mut base_embeds = BTreeMap::new();
    base_embeds.insert("a.txt".to_owned(), Sha256Hex::of_bytes(b"alpha"));
    base_embeds.insert("z.txt".to_owned(), Sha256Hex::of_bytes(b"zeta"));
    let mut reordered_embeds = BTreeMap::new();
    reordered_embeds.insert("z.txt".to_owned(), Sha256Hex::of_bytes(b"zeta"));
    reordered_embeds.insert("a.txt".to_owned(), Sha256Hex::of_bytes(b"alpha"));

    let mut base_with_embeds = base;
    base_with_embeds.embedded_inputs = base_embeds;
    reordered.embedded_inputs = reordered_embeds;

    assert_eq!(digest(&base_with_embeds), digest(&reordered));
    assert_eq!(
        base_with_embeds.reuse_eligibility(),
        ReuseEligibility::Enabled(digest(&base_with_embeds))
    );

    let json_a = base_with_embeds
        .to_canonical_json()
        .expect("serialize base");
    let json_b = reordered.to_canonical_json().expect("serialize reordered");
    assert_eq!(json_a, json_b);

    let decoded = EffectivePolicyFingerprint::from_canonical_json(&json_a).expect("decode json");
    assert_eq!(decoded, base_with_embeds);
    assert_eq!(digest(&decoded), digest(&base_with_embeds));
}

#[test]
fn producer_identity_mutations_change_digest() {
    let base = baseline();
    let base_digest = digest(&base);

    let mut build_changed = base.clone();
    build_changed.producer.build_identity = Some("git:fedcba9876543210".to_owned());
    assert_ne!(digest(&build_changed), base_digest);

    let mut version_changed = base.clone();
    version_changed.producer.compiler_version = "1.35.0".to_owned();
    assert_ne!(digest(&version_changed), base_digest);

    let mut feature_added = base;
    feature_added.producer.features.insert("device".to_owned());
    assert_ne!(digest(&feature_added), base_digest);
}

#[test]
fn reader_rows_digest_tracks_actual_rows_under_same_locale_name() {
    let en_pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en locale pack");
    let expected_raw_digest = Sha256Hex::of_bytes(
        &postcard::to_allocvec(&en_pack.to_image()).expect("encode en locale pack image"),
    );
    assert_eq!(
        reader_pack_rows_digest(&en_pack).expect("rows digest"),
        expected_raw_digest
    );

    let mut modified_en = en_pack.clone();
    let (key, binding) = modified_en
        .keywords
        .iter_mut()
        .next()
        .expect("en pack has at least one keyword row");
    let original_canonical = binding.canonical.clone();
    binding.aliases.push(format!("{original_canonical}_alt"));
    assert!(
        !key.is_empty(),
        "sanity check mutated keyword row exists in en pack"
    );

    let mut fp_original = baseline();
    fp_original.reader = ReaderPackFingerprint::from_pack("en", &en_pack, false, false)
        .expect("fingerprint original en");

    let mut fp_modified = baseline();
    fp_modified.reader = ReaderPackFingerprint::from_pack("en", &modified_en, false, false)
        .expect("fingerprint modified en");

    assert_eq!(fp_original.reader.locale_name, "en");
    assert_eq!(fp_modified.reader.locale_name, "en");
    assert_ne!(
        fp_original.reader.rows_digest,
        fp_modified.reader.rows_digest
    );
    assert_ne!(digest(&fp_original), digest(&fp_modified));

    let mut explicit_changed = fp_original.clone();
    explicit_changed.reader.explicit_selection = true;
    assert_ne!(digest(&explicit_changed), digest(&fp_original));

    let mut surface_changed = fp_original.clone();
    surface_changed.reader.identity_library_member_surfaces = true;
    assert_ne!(digest(&surface_changed), digest(&fp_original));
}

#[test]
fn source_edition_and_frontmatter_mutations_change_digest() {
    let base = baseline();
    let base_digest = digest(&base);

    let mut edition_changed = base.clone();
    edition_changed.source.edition = "hyginus".to_owned();
    assert_ne!(digest(&edition_changed), base_digest);

    let mut edition_explicit = base.clone();
    edition_explicit.source.edition_explicit = true;
    assert_ne!(digest(&edition_explicit), base_digest);

    let mut frontmatter_val = base.clone();
    frontmatter_val
        .source
        .frontmatter
        .insert("safe".to_owned(), "true".to_owned());
    assert_ne!(digest(&frontmatter_val), base_digest);

    let mut frontmatter_key = base;
    frontmatter_key
        .source
        .frontmatter
        .insert("deterministic".to_owned(), "true".to_owned());
    assert_ne!(digest(&frontmatter_key), base_digest);
}

#[test]
fn mode_test_diagnostic_and_lint_mutations_change_digest() {
    let base = baseline();
    let base_digest = digest(&base);

    // Command mode variants are all pairwise distinct.
    let mut mode_digests = BTreeSet::new();
    for mode in [
        CommandMode::Check,
        CommandMode::Build,
        CommandMode::Emit,
        CommandMode::Test,
        CommandMode::Run,
    ] {
        let mut fp = base.clone();
        fp.mode.command_mode = mode;
        mode_digests.insert(digest(&fp));
    }
    assert_eq!(mode_digests.len(), 5);

    let mut test_section = base.clone();
    test_section.mode.is_test_section = true;
    assert_ne!(digest(&test_section), base_digest);

    let mut self_test = base.clone();
    self_test.mode.self_test_import = Some("./self_mod".to_owned());
    assert_ne!(digest(&self_test), base_digest);

    let mut deny_warnings = base.clone();
    deny_warnings.mode.deny_warnings = true;
    assert_ne!(digest(&deny_warnings), base_digest);

    let mut deny_deprecated = base.clone();
    deny_deprecated.mode.deny_deprecated = true;
    assert_ne!(digest(&deny_deprecated), base_digest);

    let mut cap_changed = base.clone();
    cap_changed.mode.cap = DiagnosticCapPolicy::Allow;
    assert_ne!(digest(&cap_changed), base_digest);

    // Diagnostic rule order is semantically significant (later matching rules win).
    let mut rules_ab = base.clone();
    rules_ab.mode.rules = vec![
        DiagnosticPolicyRule {
            selector: "W0005".to_owned(),
            level: DiagnosticLevelPolicy::Allow,
        },
        DiagnosticPolicyRule {
            selector: "W0005".to_owned(),
            level: DiagnosticLevelPolicy::Deny,
        },
    ];
    let mut rules_ba = base.clone();
    rules_ba.mode.rules = vec![
        DiagnosticPolicyRule {
            selector: "W0005".to_owned(),
            level: DiagnosticLevelPolicy::Deny,
        },
        DiagnosticPolicyRule {
            selector: "W0005".to_owned(),
            level: DiagnosticLevelPolicy::Allow,
        },
    ];
    assert_ne!(digest(&rules_ab), digest(&rules_ba));

    // None vs Some(0) vs Some(10) complexity budgets must all differ.
    let mut budget_zero = base.clone();
    budget_zero.mode.complexity_budget = Some(0);
    let mut budget_ten = base.clone();
    budget_ten.mode.complexity_budget = Some(10);
    assert_ne!(digest(&budget_zero), base_digest);
    assert_ne!(digest(&budget_ten), digest(&budget_zero));

    let mut kernel_budget = base.clone();
    kernel_budget.mode.kernel_complexity_budget = Some(15);
    assert_ne!(digest(&kernel_budget), base_digest);

    let mut header_budget = base.clone();
    header_budget.mode.header_comment_budget = Some(0);
    assert_ne!(digest(&header_budget), base_digest);

    let mut lint_binding = base.clone();
    lint_binding
        .mode
        .lint_annotation_bindings
        .entry("gpu:shader.vertex".to_owned())
        .or_default()
        .insert("vert".to_owned());
    assert_ne!(digest(&lint_binding), base_digest);

    // Driver DiagnosticPolicy conversion preserves exact flags, rules, and cap.
    let driver_policy = DiagnosticPolicy::deny_warnings()
        .with_deny_deprecated()
        .with_allow("deprecated")
        .with_deny("W0005")
        .with_cap(radix_module::driver::CapLevel::Warn);
    let converted = base
        .mode
        .clone()
        .with_driver_diagnostic_policy(&driver_policy);
    assert!(converted.deny_warnings);
    assert!(converted.deny_deprecated);
    assert_eq!(converted.cap, DiagnosticCapPolicy::Warn);
    assert_eq!(
        converted.rules,
        vec![
            DiagnosticPolicyRule {
                selector: "deprecated".to_owned(),
                level: DiagnosticLevelPolicy::Allow,
            },
            DiagnosticPolicyRule {
                selector: "W0005".to_owned(),
                level: DiagnosticLevelPolicy::Deny,
            },
        ]
    );
}

#[test]
fn embedded_bytes_mutations_change_digest_and_normalize_paths() {
    let mut base = baseline();
    base.embedded_inputs.clear();
    base.insert_embedded_bytes("assets\\./sub/../data.bin", b"old-bytes")
        .expect("normalize and insert");
    assert!(base.embedded_inputs.contains_key("assets/data.bin"));

    let mut changed_bytes = base.clone();
    changed_bytes
        .insert_embedded_bytes("assets/data.bin", b"new-bytes")
        .expect("replace bytes");
    assert_ne!(digest(&base), digest(&changed_bytes));

    let mut extra_embed = base.clone();
    extra_embed
        .insert_embedded_bytes("assets/other.txt", b"extra")
        .expect("insert extra");
    assert_ne!(digest(&base), digest(&extra_embed));

    assert!(matches!(
        base.insert_embedded_bytes("../escape.txt", b"nope"),
        Err(PolicyFingerprintError::UnnormalizedEmbedPath { .. })
    ));
}

#[test]
fn tier_schema_wire_shape_and_lowering_switches_change_digest() {
    let base = baseline();
    let base_digest = digest(&base);

    let mut schema_v2 = base.clone();
    schema_v2.tier_lowering.profile.schema_version = 2;
    assert_ne!(digest(&schema_v2), base_digest);

    let mut wire_changed = base.clone();
    wire_changed.tier_lowering.wire_shape_digest = Sha256Hex::of_bytes(b"hir-wire-v2");
    assert_ne!(digest(&wire_changed), base_digest);

    let mut carriage_omit = base.clone();
    carriage_omit.tier_lowering.profile.provider_carriage = ProviderCarriageMode::OmitCarried;
    assert_ne!(digest(&carriage_omit), base_digest);

    let mut widen_on = base.clone();
    widen_on.tier_lowering.profile.policy = TierPolicy::Hir {
        host_float_widen: true,
        init_mode: HirInitMode::Eager,
    };
    assert_ne!(digest(&widen_on), base_digest);

    let mut init_mode = base.clone();
    init_mode.tier_lowering.profile.policy = TierPolicy::Hir {
        host_float_widen: false,
        init_mode: HirInitMode::DeferredImportedPraefixum,
    };
    assert_ne!(digest(&init_mode), base_digest);

    let mut omit_guard = base.clone();
    omit_guard.tier_lowering.omit_mir_edge_guard = true;
    assert_ne!(digest(&omit_guard), base_digest);

    // MIR policy switches.
    let mut mir_base = base.clone();
    mir_base.tier_lowering.profile.provider_carriage = ProviderCarriageMode::NotApplicable;
    mir_base.tier_lowering.profile.policy = TierPolicy::Mir {
        device_kernels: false,
        infer_kernel_helpers: true,
        range_guard_i64_edges: true,
    };
    let mir_digest = digest(&mir_base);

    let mut mir_dev = mir_base.clone();
    mir_dev.tier_lowering.profile.policy = TierPolicy::Mir {
        device_kernels: true,
        infer_kernel_helpers: true,
        range_guard_i64_edges: true,
    };
    assert_ne!(digest(&mir_dev), mir_digest);

    let mut mir_helpers = mir_base.clone();
    mir_helpers.tier_lowering.profile.policy = TierPolicy::Mir {
        device_kernels: false,
        infer_kernel_helpers: false,
        range_guard_i64_edges: true,
    };
    assert_ne!(digest(&mir_helpers), mir_digest);

    let mut mir_guard = mir_base;
    mir_guard.tier_lowering.profile.policy = TierPolicy::Mir {
        device_kernels: false,
        infer_kernel_helpers: true,
        range_guard_i64_edges: false,
    };
    assert_ne!(digest(&mir_guard), mir_digest);

    // AIR, LIR, KIR profiles are all distinct from one another and across profile values.
    let mut air_a = base.clone();
    air_a.tier_lowering.profile.provider_carriage = ProviderCarriageMode::NotApplicable;
    air_a.tier_lowering.profile.policy = TierPolicy::Air {
        transform_profile: "canonical".to_owned(),
    };
    let mut air_b = air_a.clone();
    air_b.tier_lowering.profile.policy = TierPolicy::Air {
        transform_profile: "fused".to_owned(),
    };
    let mut lir = air_a.clone();
    lir.tier_lowering.profile.policy = TierPolicy::Lir {
        host_profile: "clif-host".to_owned(),
    };
    let mut kir = air_a.clone();
    kir.tier_lowering.profile.policy = TierPolicy::Kir {
        kir_profile: "metal".to_owned(),
    };
    assert_ne!(digest(&air_a), digest(&air_b));
    assert_ne!(digest(&air_a), digest(&lir));
    assert_ne!(digest(&lir), digest(&kir));

    // Remaining lowering switches.
    let mut deny_tiers = base.clone();
    deny_tiers.tier_lowering.deny_kernel_tiers = true;
    assert_ne!(digest(&deny_tiers), base_digest);

    let mut det_kernels = base.clone();
    det_kernels.tier_lowering.deterministic_kernels = true;
    assert_ne!(digest(&det_kernels), base_digest);

    let mut providers_none = base.clone();
    providers_none.tier_lowering.providers_none = true;
    assert_ne!(digest(&providers_none), base_digest);

    let mut no_fuse = base.clone();
    no_fuse.tier_lowering.no_fuse = true;
    assert_ne!(digest(&no_fuse), base_digest);

    let mut preserve_access = base.clone();
    preserve_access
        .tier_lowering
        .preserve_imported_param_access_markers = false;
    assert_ne!(digest(&preserve_access), base_digest);

    let mut bodyless = base.clone();
    bodyless.tier_lowering.allow_bodyless_functions = true;
    assert_ne!(digest(&bodyless), base_digest);

    let mut specialize = base.clone();
    specialize.tier_lowering.cross_module_numeric_specialize = "defer_to_package".to_owned();
    assert_ne!(digest(&specialize), base_digest);

    let mut device_mode = base.clone();
    device_mode.tier_lowering.device_mode = "eligible".to_owned();
    assert_ne!(digest(&device_mode), base_digest);

    let mut kernel_lowering = base.clone();
    kernel_lowering.tier_lowering.kernel_lowering = "host".to_owned();
    assert_ne!(digest(&kernel_lowering), base_digest);

    let mut chunk_bytes = base.clone();
    chunk_bytes.tier_lowering.stream_chunk_bytes = Some(1024);
    assert_ne!(digest(&chunk_bytes), base_digest);

    let mut extra_switch = base;
    extra_switch
        .tier_lowering
        .extra_lowering_switches
        .insert("opt_level".to_owned(), "3".to_owned());
    assert_ne!(digest(&extra_switch), base_digest);
}

#[test]
fn target_identity_knobs_plugin_and_bindings_mutations_change_digest() {
    let base = baseline();
    let base_digest = digest(&base);

    let mut id_changed = base.clone();
    id_changed.target.target_identity = "hir-rust".to_owned();
    assert_ne!(digest(&id_changed), base_digest);

    let mut explicit_changed = base.clone();
    explicit_changed.target.target_explicit = false;
    assert_ne!(digest(&explicit_changed), base_digest);

    let mut plugin_changed = base.clone();
    plugin_changed.target.plugin_compatibility = Some("emit-c:protocol-v3".to_owned());
    assert_ne!(digest(&plugin_changed), base_digest);

    let mut knob_changed = base.clone();
    knob_changed
        .target
        .target_knobs
        .insert("host_worker_count".to_owned(), "4".to_owned());
    assert_ne!(digest(&knob_changed), base_digest);

    let mut fn_binding = base.clone();
    fn_binding
        .target
        .function_bindings
        .insert("norma:math.sin".to_owned(), "sin".to_owned());
    assert_ne!(digest(&fn_binding), base_digest);

    let mut ty_binding = base.clone();
    ty_binding
        .target
        .type_bindings
        .insert("gpu:vec.Vec2".to_owned(), "vec2<f32>".to_owned());
    assert_ne!(digest(&ty_binding), base_digest);

    let mut ann_binding = base.clone();
    ann_binding
        .target
        .annotation_bindings
        .insert("gpu:stage.compute".to_owned(), "@compute".to_owned());
    assert_ne!(digest(&ann_binding), base_digest);

    let mut bindings_explicit = base;
    bindings_explicit.target.target_bindings_explicit = true;
    assert_ne!(digest(&bindings_explicit), base_digest);
}

#[test]
fn unknown_build_identity_and_untracked_reads_explicitly_disable_reuse() {
    for bad_build_id in [
        None,
        Some(""),
        Some("   "),
        Some("unknown"),
        Some("UNKNOWN"),
    ] {
        let mut fp = baseline();
        fp.producer.build_identity = bad_build_id.map(str::to_owned);
        assert!(!fp.producer.has_known_build_identity());
        assert_eq!(
            fp.compute_digest(),
            Err(PolicyFingerprintError::ReuseDisabled(
                PolicyDisableReason::UnknownProducerBuildIdentity
            ))
        );
        assert_eq!(
            fp.reuse_eligibility(),
            ReuseEligibility::Disabled(PolicyDisableReason::UnknownProducerBuildIdentity)
        );
        assert!(!fp.reuse_eligibility().is_enabled());
        assert!(fp.reuse_eligibility().digest().is_none());
        assert_eq!(
            fp.reuse_eligibility().disable_reason(),
            Some(&PolicyDisableReason::UnknownProducerBuildIdentity)
        );

        // Disabled records can still serialize for diagnostics and stay disabled after decoding.
        let json = fp.to_canonical_json().expect("serialize disabled record");
        let reparsed =
            EffectivePolicyFingerprint::from_canonical_json(&json).expect("decode disabled record");
        assert_eq!(
            reparsed.reuse_eligibility(),
            ReuseEligibility::Disabled(PolicyDisableReason::UnknownProducerBuildIdentity)
        );
    }

    let mut untracked = baseline();
    untracked.untracked_inputs_observed = true;
    untracked.untracked_inputs_detail = Some("read env FABER_CUSTOM".to_owned());
    let expected_reason = PolicyDisableReason::UntrackedInputsObserved {
        detail: Some("read env FABER_CUSTOM".to_owned()),
    };
    assert_eq!(
        untracked.compute_digest(),
        Err(PolicyFingerprintError::ReuseDisabled(
            expected_reason.clone()
        ))
    );
    assert_eq!(
        untracked.reuse_eligibility(),
        ReuseEligibility::Disabled(expected_reason)
    );

    let json = untracked.to_canonical_json().expect("serialize untracked");
    let decoded = EffectivePolicyFingerprint::from_canonical_json(&json).expect("decode untracked");
    assert!(!decoded.reuse_eligibility().is_enabled());
}

#[test]
fn missing_required_fields_schema_mismatches_and_invalid_values_fail_closed() {
    let base = baseline();

    let mut missing_version = base.clone();
    missing_version.producer.compiler_version = "  ".to_owned();
    assert_eq!(
        missing_version.compute_digest(),
        Err(PolicyFingerprintError::ReuseDisabled(
            PolicyDisableReason::MissingRequiredField {
                field: "producer.compiler_version".to_owned(),
            }
        ))
    );

    let mut missing_locale = base.clone();
    missing_locale.reader.locale_name = String::new();
    assert!(matches!(
        missing_locale.reuse_eligibility(),
        ReuseEligibility::Disabled(PolicyDisableReason::MissingRequiredField { ref field })
        if field == "reader.locale_name"
    ));

    let mut missing_edition = base.clone();
    missing_edition.source.edition = String::new();
    assert!(matches!(
        missing_edition.reuse_eligibility(),
        ReuseEligibility::Disabled(PolicyDisableReason::MissingRequiredField { ref field })
        if field == "source.edition"
    ));

    let mut missing_target = base.clone();
    missing_target.target.target_identity = String::new();
    assert!(matches!(
        missing_target.reuse_eligibility(),
        ReuseEligibility::Disabled(PolicyDisableReason::MissingRequiredField { ref field })
        if field == "target.target_identity"
    ));

    let mut wrong_schema = base.clone();
    wrong_schema.schema_version = 99;
    assert_eq!(
        wrong_schema.compute_digest(),
        Err(PolicyFingerprintError::UnsupportedSchemaVersion {
            found: 99,
            expected: POLICY_FINGERPRINT_SCHEMA_VERSION,
        })
    );
    assert_eq!(
        wrong_schema.reuse_eligibility(),
        ReuseEligibility::Disabled(PolicyDisableReason::UnsupportedSchemaVersion {
            found: 99,
            expected: POLICY_FINGERPRINT_SCHEMA_VERSION,
        })
    );

    // JSON-level refusal for future schema version, missing required field, and unknown field.
    assert_eq!(
        EffectivePolicyFingerprint::from_canonical_json(r#"{"schema_version":2,"future":true}"#),
        Err(PolicyFingerprintError::UnsupportedSchemaVersion {
            found: 2,
            expected: POLICY_FINGERPRINT_SCHEMA_VERSION,
        })
    );
    assert_eq!(
        EffectivePolicyFingerprint::from_canonical_json(r#"{"producer":{}}"#),
        Err(PolicyFingerprintError::ReuseDisabled(
            PolicyDisableReason::MissingRequiredField {
                field: "schema_version".to_owned(),
            }
        ))
    );

    let full_json = base.to_canonical_json().expect("serialize base");
    let mut object: serde_json::Value =
        serde_json::from_str(&full_json).expect("parse serialized json");
    object
        .as_object_mut()
        .expect("root object")
        .remove("embedded_inputs");
    assert_eq!(
        EffectivePolicyFingerprint::from_canonical_json(&object.to_string()),
        Err(PolicyFingerprintError::ReuseDisabled(
            PolicyDisableReason::MissingRequiredField {
                field: "embedded_inputs".to_owned(),
            }
        ))
    );

    let mut with_unknown: serde_json::Value =
        serde_json::from_str(&full_json).expect("parse serialized json");
    with_unknown
        .as_object_mut()
        .expect("root object")
        .insert("unexpected".to_owned(), serde_json::json!(1));
    assert!(matches!(
        EffectivePolicyFingerprint::from_canonical_json(&with_unknown.to_string()),
        Err(PolicyFingerprintError::InvalidEncoding { .. })
    ));

    // Unnormalized embed path directly inserted into the map is rejected.
    let mut bad_embed = base;
    bad_embed
        .embedded_inputs
        .insert("assets/../secret.txt".to_owned(), Sha256Hex::of_bytes(b"x"));
    assert!(matches!(
        bad_embed.compute_digest(),
        Err(PolicyFingerprintError::UnnormalizedEmbedPath { .. })
    ));
    assert!(!bad_embed.reuse_eligibility().is_enabled());
}
