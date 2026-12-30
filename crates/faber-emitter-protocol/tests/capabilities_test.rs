//! External emitter capability negotiation tests for package provider carriage.

use faber_emitter_protocol::{Capabilities, HIR_SCHEMA, parse_refusals, unsupported_emission};

fn descriptor(extra_fields: &str) -> String {
    format!(
        r#"{{"protocol_version":1,"target":"wasm","description":"Wasm plugin","output_extension":"wasm","supports_package":true,"supports_build":true,"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]{extra_fields}}}"#
    )
}

#[test]
fn package_omit_local_providers_defaults_false_and_parses_explicit_booleans() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(!legacy.package_omit_local_providers);
    legacy.validate().expect("legacy descriptor validates");
    legacy.check_target("wasm").expect("target matches");

    let disabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_omit_local_providers":false"#))
            .expect("explicit false descriptor");
    assert!(!disabled.package_omit_local_providers);
    disabled.validate().expect("disabled descriptor validates");

    let enabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_omit_local_providers":true"#))
            .expect("explicit true descriptor");
    assert!(enabled.package_omit_local_providers);
    enabled.validate().expect("enabled descriptor validates");
    enabled.check_target("wasm").expect("target matches");
}

#[test]
fn package_omit_local_providers_rejects_non_boolean_and_preserves_schema_and_target_checks() {
    let invalid = serde_json::from_str::<Capabilities>(&descriptor(
        r#","package_omit_local_providers":"yes""#,
    ));
    assert!(
        invalid.is_err(),
        "non-boolean package_omit_local_providers must fail deserialization"
    );

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_omit_local_providers":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("descriptor with wrong HIR schema parses");
    assert!(mismatched.package_omit_local_providers);
    let err = mismatched
        .validate()
        .expect_err("schema mismatch must fail validation");
    assert!(
        err.contains("hir") && err.contains("schema version"),
        "{err}"
    );

    let compatible: Capabilities =
        serde_json::from_str(&descriptor(r#","package_omit_local_providers":true"#))
            .expect("compatible descriptor");
    let target_err = compatible
        .check_target("other")
        .expect_err("target mismatch must fail closed");
    assert!(target_err.contains("wasm"), "{target_err}");
}

#[test]
fn refusal_parsing_and_unsupported_emission_remain_intact() {
    let stderr = concat!(
        r#"{"kind":"refusal","category":"not_yet","target":"wasm","issue":"wasm_unsupported","shape":"kernel","message":"kernels are unsupported"}"#,
        "\n"
    );
    let (refusals, other) = parse_refusals(stderr);
    assert!(other.is_empty());
    assert_eq!(refusals.len(), 1);
    let faber_emitter_protocol::Refusal {
        category,
        target,
        issue,
        shape,
        message: refusal_text,
        ..
    } = &refusals[0];
    assert_eq!(category, "not_yet");
    assert_eq!(target.as_str(), Some("wasm"));
    assert_eq!(issue.as_str(), Some("wasm_unsupported"));
    assert_eq!(shape.as_deref(), Some("kernel"));
    assert_eq!(refusal_text, "kernels are unsupported");

    let diagnostic = unsupported_emission("wasm", Some(2), b"", stderr.as_bytes())
        .expect("structured target-bound not_yet refusal must decode");
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::diagnostics::DiagnosticId::CodegenUnsupportedNotYet)
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "wasm")
    );
}

#[test]
fn package_compact_hir_defaults_false_and_is_independent_of_provider_omission() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(!legacy.package_compact_hir);
    assert!(!legacy.package_omit_local_providers);
    legacy.validate().expect("legacy descriptor validates");

    let with_unknown: Capabilities = serde_json::from_str(&descriptor(
        r#","package_compact_hir":true,"future_capability_flag":true,"future_meta":{"v":1}"#,
    ))
    .expect("unknown fields must be ignored cleanly");
    assert!(with_unknown.package_compact_hir);
    assert!(!with_unknown.package_omit_local_providers);
    with_unknown
        .validate()
        .expect("descriptor with unknown fields validates");

    for omit in [false, true] {
        for compact in [false, true] {
            let extra = format!(
                r#","package_omit_local_providers":{omit},"package_compact_hir":{compact}"#
            );
            let caps: Capabilities =
                serde_json::from_str(&descriptor(&extra)).expect("valid boolean combination");
            assert_eq!(caps.package_omit_local_providers, omit);
            assert_eq!(caps.package_compact_hir, compact);
            caps.validate().expect("combination validates");
            caps.check_target("wasm").expect("target matches");
        }
    }
}

#[test]
fn package_compact_hir_rejects_non_boolean_and_preserves_schema_and_target_checks() {
    let invalid =
        serde_json::from_str::<Capabilities>(&descriptor(r#","package_compact_hir":"yes""#));
    assert!(
        invalid.is_err(),
        "non-boolean package_compact_hir must fail deserialization"
    );

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_compact_hir":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("descriptor with wrong HIR schema parses");
    assert!(mismatched.package_compact_hir);
    let err = mismatched
        .validate()
        .expect_err("schema mismatch must fail validation");
    assert!(
        err.contains("hir") && err.contains("schema version"),
        "{err}"
    );

    let compatible: Capabilities =
        serde_json::from_str(&descriptor(r#","package_compact_hir":true"#))
            .expect("compatible descriptor");
    let target_err = compatible
        .check_target("other")
        .expect_err("target mismatch must fail closed");
    assert!(target_err.contains("wasm"), "{target_err}");
}

#[test]
fn package_bfab_versions_defaults_empty_and_negotiates_independently() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(legacy.package_bfab_versions.is_empty());
    assert_eq!(legacy.negotiate_package_bfab_version(), None);
    legacy.validate().expect("legacy descriptor validates");

    let future_only: Capabilities =
        serde_json::from_str(&descriptor(r#","package_bfab_versions":[2,99]"#))
            .expect("future-only BFAB descriptor parses");
    assert_eq!(future_only.package_bfab_versions, vec![2, 99]);
    assert_eq!(future_only.negotiate_package_bfab_version(), None);
    future_only
        .validate()
        .expect("future-only BFAB descriptor validates");

    let mixed: Capabilities =
        serde_json::from_str(&descriptor(r#","package_bfab_versions":[2,1,99]"#))
            .expect("mixed BFAB descriptor parses");
    assert_eq!(mixed.negotiate_package_bfab_version(), Some(1));

    for omit in [false, true] {
        for compact in [false, true] {
            let extra = format!(
                r#","package_omit_local_providers":{omit},"package_compact_hir":{compact},"package_bfab_versions":[1]"#
            );
            let caps: Capabilities =
                serde_json::from_str(&descriptor(&extra)).expect("valid combination");
            assert_eq!(caps.package_omit_local_providers, omit);
            assert_eq!(caps.package_compact_hir, compact);
            assert_eq!(caps.negotiate_package_bfab_version(), Some(1));
            caps.validate().expect("combination validates");
        }
    }

    let no_pkg = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":false,"package_bfab_versions":[1],"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA}}}]}}"#
    );
    let no_pkg_caps: Capabilities = serde_json::from_str(&no_pkg).expect("no package caps");
    assert_eq!(no_pkg_caps.negotiate_package_bfab_version(), None);

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_bfab_versions":[1],"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("mismatched schema descriptor parses");
    assert_eq!(mismatched.negotiate_package_bfab_version(), Some(1));
    let err = mismatched
        .validate()
        .expect_err("schema mismatch must fail validation");
    assert!(
        err.contains("hir") && err.contains("schema version"),
        "{err}"
    );
}

#[test]
fn package_bfab_versions_rejects_malformed_types() {
    for bad in [
        r#","package_bfab_versions":true"#,
        r#","package_bfab_versions":"1""#,
        r#","package_bfab_versions":["1"]"#,
        r#","package_bfab_versions":[-1]"#,
        r#","package_bfab_versions":[70000]"#,
    ] {
        assert!(
            serde_json::from_str::<Capabilities>(&descriptor(bad)).is_err(),
            "malformed package_bfab_versions must fail deserialization: {bad}"
        );
    }
}

#[test]
fn package_module_digests_defaults_false_and_is_independent() {
    let legacy: Capabilities =
        serde_json::from_str(&descriptor("")).expect("legacy descriptor without field");
    assert!(!legacy.package_module_digests);
    legacy.validate().expect("legacy descriptor validates");

    let disabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_module_digests":false"#))
            .expect("explicit false descriptor");
    assert!(!disabled.package_module_digests);
    disabled.validate().expect("disabled descriptor validates");

    let enabled: Capabilities =
        serde_json::from_str(&descriptor(r#","package_module_digests":true"#))
            .expect("explicit true descriptor");
    assert!(enabled.package_module_digests);
    assert!(!enabled.package_omit_local_providers);
    assert!(!enabled.package_compact_hir);
    assert!(enabled.package_bfab_versions.is_empty());
    enabled.validate().expect("enabled descriptor validates");
    enabled.check_target("wasm").expect("target matches");

    let invalid =
        serde_json::from_str::<Capabilities>(&descriptor(r#","package_module_digests":"yes""#));
    assert!(
        invalid.is_err(),
        "non-boolean package_module_digests must fail deserialization"
    );

    let wrong_schema = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_module_digests":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    let mismatched: Capabilities =
        serde_json::from_str(&wrong_schema).expect("descriptor with wrong HIR schema parses");
    assert!(mismatched.package_module_digests);
    assert!(
        mismatched.validate().is_err(),
        "schema mismatch must still fail validation"
    );
}

#[test]
fn negotiate_legacy_canonical_overlapping_mixed_and_disjoint_tiers() {
    use faber_emitter_protocol::{
        HostTierSupport, MIR_SCHEMA, NegotiatedTier, PACKAGE_MIR_SCHEMA, Tier, WireFamily,
    };

    // Legacy-only descriptor keeps working unchanged.
    let legacy_caps: Capabilities = serde_json::from_str(&descriptor("")).expect("legacy parses");
    let negotiated = legacy_caps
        .negotiate_tiers(false, HostTierSupport::current)
        .expect("legacy negotiates");
    assert_eq!(
        negotiated,
        vec![NegotiatedTier {
            tier: Tier::Hir,
            family: WireFamily::Legacy,
            version: HIR_SCHEMA,
        }]
    );
    assert_eq!(legacy_caps.input_tiers[0].schema_version, HIR_SCHEMA);
    assert_eq!(legacy_caps.input_tiers[0].schema_versions, vec![HIR_SCHEMA]);
    assert!(legacy_caps.input_tiers[0].formats.is_empty());
    assert!(legacy_caps.input_tiers[0].features.is_empty());

    // Legacy multi-version map chooses highest mutual legacy version.
    let multi_legacy: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"example","input_tiers":["hir"],"schema_versions":{{"hir":[{prev},{HIR_SCHEMA},{next}]}}}}"#,
        prev = HIR_SCHEMA - 1,
        next = HIR_SCHEMA + 1,
    ))
    .expect("multi legacy parses");
    assert_eq!(
        multi_legacy.input_tiers[0].schema_versions,
        vec![HIR_SCHEMA - 1, HIR_SCHEMA, HIR_SCHEMA + 1]
    );
    assert_eq!(
        multi_legacy
            .negotiate_tiers(false, |tier, pkg| {
                let _ = (tier, pkg);
                HostTierSupport {
                    legacy_schemas: vec![HIR_SCHEMA - 1, HIR_SCHEMA],
                    canonical_formats: vec![],
                }
            })
            .expect("multi legacy negotiates"),
        vec![NegotiatedTier {
            tier: Tier::Hir,
            family: WireFamily::Legacy,
            version: HIR_SCHEMA,
        }]
    );

    // Canonical-only descriptor parses cleanly, fails on legacy-only host, passes on canonical host.
    let canonical_only: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"example","output_extension":"ex","input_tiers":[{"tier":"hir","formats":[1,2],"features":["targeted-break-v1","rational-v1"]}]}"#,
    )
    .expect("canonical-only parses");
    assert_eq!(canonical_only.input_tiers[0].schema_version, 0);
    assert!(canonical_only.input_tiers[0].legacy_versions().is_empty());
    assert_eq!(canonical_only.input_tiers[0].formats, vec![1, 2]);
    assert_eq!(
        canonical_only.input_tiers[0].features,
        vec!["rational-v1".to_owned(), "targeted-break-v1".to_owned()]
    );
    assert!(
        canonical_only.validate().is_ok(),
        "canonical HIR format 1 must validate on dual-capable host"
    );
    assert_eq!(
        canonical_only
            .negotiate_tiers(false, HostTierSupport::current)
            .expect("canonical HIR negotiates on current host"),
        vec![NegotiatedTier {
            tier: Tier::Hir,
            family: WireFamily::Canonical,
            version: 1,
        }]
    );
    assert!(
        canonical_only
            .negotiate_tiers(false, |_, _| HostTierSupport {
                legacy_schemas: vec![HIR_SCHEMA],
                canonical_formats: vec![],
            })
            .is_err(),
        "canonical-only descriptor must still fail on a legacy-only host"
    );
    assert_eq!(
        canonical_only
            .negotiate_tiers(false, |_, _| HostTierSupport {
                legacy_schemas: vec![HIR_SCHEMA],
                canonical_formats: vec![1],
            })
            .expect("canonical negotiates on canonical host"),
        vec![NegotiatedTier {
            tier: Tier::Hir,
            family: WireFamily::Canonical,
            version: 1,
        }]
    );
    assert_eq!(
        canonical_only
            .negotiate_tiers(false, |_, _| HostTierSupport {
                legacy_schemas: vec![],
                canonical_formats: vec![1, 2],
            })
            .expect("canonical picks highest mutual version"),
        vec![NegotiatedTier {
            tier: Tier::Hir,
            family: WireFamily::Canonical,
            version: 2,
        }]
    );

    // AIR legacy 1 and AIR canonical 1 must never alias on a legacy-only host.
    let air_canonical: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","standalone_air":true,"input_tiers":[{"tier":"air","formats":[1]}]}"#,
    )
    .expect("air canonical parses");
    let air_err = air_canonical
        .negotiate_tiers(false, HostTierSupport::current)
        .expect_err("canonical AIR format 1 must not alias legacy AIR schema 1");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: Capabilities::negotiate_tiers returns rendered code string.
    assert!(
        air_err.contains("E1933") && air_err.contains("family=canonical"),
        "{air_err}"
    );

    // Overlapping transitional descriptor prefers canonical on current dual-capable host,
    // and falls back to legacy on a legacy-only host.
    let transitional: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"example","output_extension":"ex","input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"formats":[1],"features":["partial-output-v1","rational-v1"]}}]}}"#
    ))
    .expect("transitional parses");
    transitional.validate().expect("transitional validates");
    assert_eq!(
        transitional
            .negotiate_tiers(false, |_, _| HostTierSupport {
                legacy_schemas: vec![HIR_SCHEMA],
                canonical_formats: vec![],
            })
            .expect("falls back to legacy on legacy-only host"),
        vec![NegotiatedTier {
            tier: Tier::Hir,
            family: WireFamily::Legacy,
            version: HIR_SCHEMA,
        }]
    );
    assert_eq!(
        transitional
            .negotiate_tiers(false, HostTierSupport::current)
            .expect("prefers canonical on current dual-capable host"),
        vec![NegotiatedTier {
            tier: Tier::Hir,
            family: WireFamily::Canonical,
            version: 1,
        }]
    );

    // Mixed-tier descriptor negotiates canonical for HIR and legacy for MIR independently.
    let mixed: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"example","output_extension":"ex","input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"formats":[1]}},{{"tier":"mir","schema_versions":[{MIR_SCHEMA},{PACKAGE_MIR_SCHEMA}]}}]}}"#
    ))
    .expect("mixed parses");
    let mixed_result = mixed
        .negotiate_tiers(false, |tier, pkg| match tier {
            Tier::Hir => HostTierSupport {
                legacy_schemas: vec![HIR_SCHEMA],
                canonical_formats: vec![1],
            },
            _ => HostTierSupport::current(tier, pkg),
        })
        .expect("mixed negotiates");
    assert_eq!(
        mixed_result,
        vec![
            NegotiatedTier {
                tier: Tier::Hir,
                family: WireFamily::Canonical,
                version: 1,
            },
            NegotiatedTier {
                tier: Tier::Mir,
                family: WireFamily::Legacy,
                version: PACKAGE_MIR_SCHEMA,
            },
        ]
    );

    // Disjoint canonical versions fail closed with E1933.
    let disjoint: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"example","output_extension":"ex","input_tiers":[{"tier":"hir","formats":[3]}]}"#,
    )
    .expect("disjoint parses");
    let err = disjoint
        .negotiate_tiers(false, |_, _| HostTierSupport {
            legacy_schemas: vec![],
            canonical_formats: vec![1, 2],
        })
        .expect_err("disjoint versions must fail closed");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: Capabilities::negotiate_tiers returns rendered code string.
    assert!(
        err.contains("E1933") && err.contains("family=canonical"),
        "{err}"
    );

    // Dual-capable transitional mismatch prefers reporting the canonical mismatch.
    let dual_disjoint: Capabilities = serde_json::from_str(&format!(
        r#"{{"protocol_version":1,"target":"example","output_extension":"ex","input_tiers":[{{"tier":"hir","schema_version":{prev},"formats":[3]}}]}}"#,
        prev = HIR_SCHEMA - 1,
    ))
    .expect("dual disjoint parses");
    let dual_err = dual_disjoint
        .negotiate_tiers(false, |_, _| HostTierSupport {
            legacy_schemas: vec![HIR_SCHEMA],
            canonical_formats: vec![1, 2],
        })
        .expect_err("dual disjoint must fail closed");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: Capabilities::negotiate_tiers returns rendered code string.
    assert!(
        dual_err.contains("E1933")
            && dual_err.contains("family=canonical")
            && dual_err.contains("plugin_schema=3")
            && dual_err.contains("host_schema=2"),
        "{dual_err}"
    );
}

#[test]
fn feature_admission_checks_subset_and_rejects_invalid_descriptors() {
    use faber_emitter_protocol::{HostTierSupport, RequiredFeature, Tier};

    let caps: Capabilities = serde_json::from_str(
        r#"{"protocol_version":1,"target":"example","output_extension":"ex","input_tiers":[{"tier":"hir","formats":[1],"features":["partial-output-v1","partial-output-v1"]}]}"#,
    )
    .expect("valid canonical descriptor with duplicate feature deduplicates");
    assert_eq!(
        caps.input_tiers[0].features,
        vec!["partial-output-v1".to_owned()]
    );

    // Empty requires passes on any format-matching emitter.
    let dual_host = |_, _| HostTierSupport {
        legacy_schemas: vec![],
        canonical_formats: vec![1],
    };
    caps.check_dispatch_negotiated(false, false, |_| true, dual_host, &[])
        .expect("empty requires passes");
    let ok_req = [RequiredFeature::new("partial-output-v1")];
    caps.check_dispatch_negotiated(false, false, |_| true, dual_host, &[(Tier::Hir, &ok_req)])
        .expect("supported requires passes");

    let missing_req = [
        RequiredFeature::new("targeted-break-v1").with_location(
            Some("src/calc.fab"),
            Some(radix::diagnostics::Span::new(10, 20)),
        ),
        RequiredFeature::new("rational-v1").with_location(
            Some("src/calc.fab"),
            Some(radix::diagnostics::Span::new(1, 5)),
        ),
    ];
    let negotiated = caps
        .negotiate_tiers(false, dual_host)
        .expect("canonical negotiates");
    let diag = caps
        .check_tier_features(negotiated[0], &missing_req)
        .expect_err("missing features must produce diagnostic");
    assert_eq!(
        diag.diagnostic_id,
        Some(radix::diagnostics::DiagnosticId::EmitterMissingFeatures)
    );
    assert_eq!(diag.code, Some("E1979"));
    assert_eq!(
        radix::diagnostics::parse_arg_value(&diag.args, "missing").as_deref(),
        Some("rational-v1,targeted-break-v1")
    );
    assert_eq!(diag.file, "src/calc.fab");
    assert_eq!(diag.span, Some(radix::diagnostics::Span::new(1, 5)));

    let err = caps
        .check_dispatch_negotiated(
            false,
            false,
            |_| true,
            dual_host,
            &[(Tier::Hir, &missing_req)],
        )
        .expect_err("missing features must fail before dispatch");
    assert!(err.rendered);
    let rendered = err.to_string();
    assert!(
        rendered.contains("rational-v1") && rendered.contains("targeted-break-v1"),
        "{rendered}"
    );

    // Reject invalid feature tag grammar, zero/empty formats, empty schema_versions, and conflicts.
    for bad in [
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","formats":[1],"features":["Rational-v1"]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","formats":[1],"features":["rational"]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","formats":[1],"features":["rational-v0"]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","formats":[1],"features":["bad_tag-v1"]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","formats":[0]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","formats":[]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","format":0}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","format":1,"formats":[2]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir","schema_versions":[]}]}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":["hir"],"schema_versions":{"hir":[]}}"#,
        r#"{"protocol_version":1,"target":"ex","input_tiers":[{"tier":"hir"}]}"#,
    ] {
        assert!(
            serde_json::from_str::<Capabilities>(bad).is_err(),
            "malformed descriptor must fail: {bad}"
        );
    }
}

#[test]
fn legacy_mir_edge_guard_omission_is_refused_fail_closed() {
    use faber_emitter_protocol::MIR_SCHEMA;

    let canonical_json = format!(
        r#"{{"protocol_version":1,"target":"basic","input_tiers":[{{"tier":"mir","schema_version":{MIR_SCHEMA}}}]}}"#
    );
    let canonical: Capabilities =
        serde_json::from_str(&canonical_json).expect("canonical MIR descriptor parses");
    assert!(canonical.mir_options.is_none());
    canonical
        .check_profiles()
        .expect("canonical MIR descriptor without mir_options passes");

    let legacy_omit_json = format!(
        r#"{{"protocol_version":1,"target":"basic","input_tiers":[{{"tier":"mir","schema_version":{MIR_SCHEMA}}}],"mir_options":{{"range_guard_i64_edges":false}}}}"#
    );
    let legacy_omit: Capabilities =
        serde_json::from_str(&legacy_omit_json).expect("legacy omit descriptor parses for refusal");
    let err = legacy_omit
        .check_profiles()
        .expect_err("legacy range_guard_i64_edges: false must fail closed");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: Capabilities::check_profiles returns a plain error string.
    assert!(
        err.contains("range_guard_i64_edges: false") && err.contains("canonical MIR"),
        "{err}"
    );
}

#[test]
fn host_linked_object_emitter_admits_object_only_lir_build_and_run() {
    use faber_emitter_protocol::{LIR_SCHEMA, Tier};

    let isa_json = format!(
        r#"{{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["lir"],"schema_versions":{{"lir":{LIR_SCHEMA}}}}}"#
    );
    let isa: Capabilities = serde_json::from_str(&isa_json).expect("isa descriptor parses");
    assert!(isa.is_host_linked_object_emitter());
    let ext = isa
        .check_dispatch(false, true, |tier| tier == Tier::Lir)
        .expect("object-only lir emitter must allow host-owned build");
    assert_eq!(ext, Some("o"));
    isa.check_host_run(false, |tier| tier == Tier::Lir)
        .expect("object-only lir emitter must allow host-owned run");

    for non_host_linked in [
        format!(
            r#"{{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":false,"supports_build":true,"supports_run":false,"input_tiers":["lir"],"schema_versions":{{"lir":{LIR_SCHEMA}}}}}"#
        ),
        format!(
            r#"{{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":false,"supports_build":false,"distinct_build_verb":true,"supports_run":false,"input_tiers":["lir"],"schema_versions":{{"lir":{LIR_SCHEMA}}}}}"#
        ),
        format!(
            r#"{{"protocol_version":1,"target":"isa","output_extension":"s","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["lir"],"schema_versions":{{"lir":{LIR_SCHEMA}}}}}"#
        ),
        r#"{"protocol_version":1,"target":"obj","output_extension":"o","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["hir"],"schema_versions":{"hir":1}}"#.to_owned(),
    ] {
        let caps: Capabilities =
            serde_json::from_str(&non_host_linked).expect("descriptor parses");
        assert!(
            !caps.is_host_linked_object_emitter(),
            "should not classify as host-linked object emitter: {non_host_linked}"
        );
    }
}

#[test]
fn lir_negotiates_canonical_format_1_and_refuses_missing_features_pre_dispatch() {
    use faber_emitter_protocol::{
        HostTierSupport, LIR_CANONICAL_FORMAT, LIR_SCHEMA, NegotiatedTier, RequiredFeature, Tier,
        WireFamily,
    };

    // Legacy-only LIR descriptor stays on Legacy schema 1.
    let legacy_json = format!(
        r#"{{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":["lir"],"schema_versions":{{"lir":{LIR_SCHEMA}}}}}"#
    );
    let legacy: Capabilities = serde_json::from_str(&legacy_json).expect("legacy lir descriptor");
    let (_, negotiated) = legacy
        .check_dispatch_negotiated(
            false,
            false,
            |tier| tier == Tier::Lir,
            HostTierSupport::current,
            &[],
        )
        .expect("legacy lir negotiates");
    assert_eq!(
        negotiated,
        vec![NegotiatedTier {
            tier: Tier::Lir,
            family: WireFamily::Legacy,
            version: LIR_SCHEMA,
        }]
    );

    // Dual-capable LIR descriptor prefers Canonical format 1 over Legacy schema 1.
    let dual_json = format!(
        r#"{{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":[{{"tier":"lir","schema_version":{LIR_SCHEMA},"formats":[{LIR_CANONICAL_FORMAT}],"features":["atomics-v1","int-64-v1","multi-return-v1"]}}]}}"#
    );
    let dual: Capabilities = serde_json::from_str(&dual_json).expect("dual lir descriptor");
    let reqs = [
        RequiredFeature::new("int-64-v1").with_location(Some("src/main.fab"), None),
        RequiredFeature::new("func-addr-v1").with_location(
            Some("src/cb.fab"),
            Some(radix::diagnostics::Span::new(10, 22)),
        ),
    ];
    let err = dual
        .check_dispatch_negotiated(
            false,
            false,
            |tier| tier == Tier::Lir,
            HostTierSupport::current,
            &[(Tier::Lir, &reqs)],
        )
        .expect_err("missing func-addr-v1 must refuse pre-dispatch");
    let msg = err.to_string();
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: Failure::to_string renders the coded diagnostic line.
    assert!(msg.contains("E1979"), "expected E1979, got: {msg}");
    assert!(
        msg.contains("func-addr-v1"),
        "expected missing tag, got: {msg}"
    );
    assert!(
        msg.contains("src/cb.fab:10:22"),
        "expected provenance, got: {msg}"
    );

    let supported = [RequiredFeature::new("int-64-v1")];
    let (_, negotiated) = dual
        .check_dispatch_negotiated(
            false,
            false,
            |tier| tier == Tier::Lir,
            HostTierSupport::current,
            &[(Tier::Lir, &supported)],
        )
        .expect("supported lir features admit dispatch");
    assert_eq!(
        negotiated,
        vec![NegotiatedTier {
            tier: Tier::Lir,
            family: WireFamily::Canonical,
            version: LIR_CANONICAL_FORMAT,
        }]
    );
}

#[test]
fn wasm_advertised_hir_schema_is_checked_against_current_compiler() {
    let source = include_str!("../../../emitters/wasm/src/protocol.fab");
    let json = source
        .split_once("return «")
        .and_then(|(_, rest)| rest.split_once('»'))
        .map(|(json, _)| json.replace('↵', "\n"))
        .expect("WASM capabilities document");
    let caps: Capabilities = serde_json::from_str(&json).expect("WASM capabilities parse");
    let hir = caps
        .input_tiers
        .iter()
        .find(|tier| tier.tier == faber_emitter_protocol::Tier::Hir)
        .expect("WASM advertises HIR input");
    if !hir.schema_versions.is_empty() && hir.formats.is_empty() {
        let supported = hir.schema_versions.contains(&HIR_SCHEMA);
        assert_eq!(
            caps.validate().is_ok(),
            supported,
            "legacy HIR schema negotiation must follow the actual advertised set"
        );
    }
}

#[test]
fn valid_feature_tag_public_reexport() {
    for tag in ["a-v1", "nested-v1-v2", "simd-128-v10"] {
        assert!(faber_emitter_protocol::valid_feature_tag(tag), "{tag}");
    }
    for tag in ["", "a-v0", "a-v01", "A-v1", "a-v1é"] {
        assert!(!faber_emitter_protocol::valid_feature_tag(tag), "{tag}");
    }
}
