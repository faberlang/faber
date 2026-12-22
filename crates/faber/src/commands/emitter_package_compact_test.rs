//! Package HIR compact layout capability negotiation tests (#317).

#[cfg(all(unix, feature = "hir-fhir"))]
use super::*;

#[cfg(all(unix, feature = "hir-fhir"))]
fn capture_diamond_dispatch(
    fixture: &DiamondFixture,
    params: DiamondFixtureParams,
    target: &str,
    extra_caps: &str,
) -> (
    radix_hir_fhir::emitter_package::EmitterPackage,
    std::collections::BTreeMap<String, String>,
    DiamondTransportStats,
) {
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        target,
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        &format!(r#", "supports_package":true{extra_caps}"#),
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    let capture = dir.path().join("capture");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cp -R \"$2\" '{}' ; echo ok; fi\n",
        capture.display()
    );
    write_executable(dir.path(), &format!("faber-emit-{target}"), &script);
    let output = dir.path().join("artifact");

    with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            target,
            fixture.consumer_dir.to_str().unwrap(),
            None,
            Some(&output),
            None,
            true,
            Some(&fixture.vendor_home),
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap();
    });

    measure_transport_dir(&capture, params)
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn hir_payload_is_single_line(document: &str) -> bool {
    let split = radix::module::driver::split_frontmatter(document).unwrap();
    let section = split.hir_section().unwrap();
    let trimmed = section.content.trim_end_matches('\n');
    !trimmed.is_empty() && !trimmed.contains('\n')
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn dispatch_crosses_compact_layout_and_provider_omission_independently() {
    let params = DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    };
    let fixture = generate_shared_import_diamond(params);
    let analyzed = analyze_diamond_package(&fixture);
    let selection =
        crate::commands::emitter_package::select_local_provider_edges(&analyzed).unwrap();

    // Absent capability defaults to pretty + full (old plugin compatibility).
    let (legacy_env, legacy_docs, legacy_stats) =
        capture_diamond_dispatch(&fixture, params, "wasm", "");

    // All four (compact × reduced) combinations remain strictly independent.
    let (pretty_full_env, pretty_full_docs, pretty_full_stats) = capture_diamond_dispatch(
        &fixture,
        params,
        "wasm",
        r#", "package_compact_hir":false, "package_omit_local_providers":false"#,
    );
    let (pretty_reduced_env, pretty_reduced_docs, pretty_reduced_stats) = capture_diamond_dispatch(
        &fixture,
        params,
        "wasm",
        r#", "package_compact_hir":false, "package_omit_local_providers":true"#,
    );
    let (compact_full_env, compact_full_docs, compact_full_stats) = capture_diamond_dispatch(
        &fixture,
        params,
        "wasm",
        r#", "package_compact_hir":true, "package_omit_local_providers":false"#,
    );
    let (compact_reduced_env, compact_reduced_docs, compact_reduced_stats) =
        capture_diamond_dispatch(
            &fixture,
            params,
            "wasm",
            r#", "package_compact_hir":true, "package_omit_local_providers":true"#,
        );

    // Absent capability matches explicit false/false byte-for-byte.
    assert_eq!(legacy_docs, pretty_full_docs);
    assert_eq!(legacy_env.modules.len(), pretty_full_env.modules.len());
    assert_eq!(
        legacy_stats.direct_embedded_providers,
        pretty_full_stats.direct_embedded_providers
    );

    // Layout check: pretty payloads are multi-line; compact payloads are single-line.
    for (label, docs, expect_compact) in [
        ("pretty+full", &pretty_full_docs, false),
        ("pretty+reduced", &pretty_reduced_docs, false),
        ("compact+full", &compact_full_docs, true),
        ("compact+reduced", &compact_reduced_docs, true),
    ] {
        for (doc_name, doc_text) in docs {
            assert_eq!(
                hir_payload_is_single_line(doc_text),
                expect_compact,
                "{label} doc {doc_name} compact={expect_compact}"
            );
        }
    }

    // Carriage check: full retains local providers; reduced omits proved local providers.
    assert_eq!(
        compact_full_stats.direct_embedded_providers,
        pretty_full_stats.direct_embedded_providers
    );
    assert_eq!(
        compact_reduced_stats.direct_embedded_providers,
        pretty_reduced_stats.direct_embedded_providers
    );
    assert_eq!(
        pretty_reduced_stats.direct_embedded_providers,
        3 + params.fan_out
    );
    assert!(pretty_full_stats.direct_embedded_providers > 3 + params.fan_out);

    // Semantic equivalence across all four combinations for every module.
    let by_source = |env: &radix_hir_fhir::emitter_package::EmitterPackage,
                     docs: &std::collections::BTreeMap<String, String>| {
        env.modules
            .iter()
            .map(|m| {
                let split = radix::module::driver::split_frontmatter(&docs[&m.document]).unwrap();
                let artifact =
                    radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
                (m.source.clone(), artifact)
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };

    let pf = by_source(&pretty_full_env, &pretty_full_docs);
    let pr = by_source(&pretty_reduced_env, &pretty_reduced_docs);
    let cf = by_source(&compact_full_env, &compact_full_docs);
    let cr = by_source(&compact_reduced_env, &compact_reduced_docs);

    for source in pf.keys() {
        assert_eq!(
            radix_hir_fhir::encode_sexp(&cf[source]).unwrap(),
            radix_hir_fhir::encode_sexp(&pf[source]).unwrap(),
            "compact+full must decode identically to pretty+full for {source}"
        );
        assert_eq!(
            radix_hir_fhir::encode_sexp(&cr[source]).unwrap(),
            radix_hir_fhir::encode_sexp(&pr[source]).unwrap(),
            "compact+reduced must decode identically to pretty+reduced for {source}"
        );
        if let Some(omittable) = selection.omittable_spellings(source) {
            for spelling in omittable.keys() {
                assert!(cf[source].provider_units.contains_key(spelling));
                assert!(!cr[source].provider_units.contains_key(spelling));
            }
        }
    }

    // Compact strictly shrinks document bytes on both full and reduced carriage.
    assert!(
        compact_full_stats.total_document_bytes < pretty_full_stats.total_document_bytes,
        "compact+full must shrink bytes: pretty={} compact={}",
        pretty_full_stats.total_document_bytes,
        compact_full_stats.total_document_bytes
    );
    assert!(
        compact_reduced_stats.total_document_bytes < pretty_reduced_stats.total_document_bytes,
        "compact+reduced must shrink bytes: pretty={} compact={}",
        pretty_reduced_stats.total_document_bytes,
        compact_reduced_stats.total_document_bytes
    );
    assert!(
        compact_reduced_stats.total_document_bytes < compact_full_stats.total_document_bytes,
        "compact+reduced must shrink below compact+full: full={} reduced={}",
        compact_full_stats.total_document_bytes,
        compact_reduced_stats.total_document_bytes
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn compact_capability_tolerates_unknown_fields_and_preserves_non_wasm_opt_in() {
    let params = DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    };
    let fixture = generate_shared_import_diamond(params);

    let (_env, nonwasm_pretty, _) = capture_diamond_dispatch(&fixture, params, "otherpkg", "");
    assert!(
        nonwasm_pretty
            .values()
            .all(|doc| !hir_payload_is_single_line(doc))
    );

    let (_env, nonwasm_compact, _) = capture_diamond_dispatch(
        &fixture,
        params,
        "otherpkg",
        r#", "package_compact_hir":true, "future_plugin_hint":"ignored""#,
    );
    assert!(
        nonwasm_compact
            .values()
            .all(|doc| hir_payload_is_single_line(doc))
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn compact_capability_preserves_schema_mismatch_rational_and_standalone_invariance() {
    let fixture = generate_shared_import_diamond(DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    });

    // 1. Schema mismatch fails closed before invoking plugin even with package_compact_hir: true.
    let dir = tempfile::tempdir().unwrap();
    let bad_caps = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_compact_hir":true,"package_omit_local_providers":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        HIR_SCHEMA + 1
    );
    std::fs::write(dir.path().join("caps.json"), bad_caps).unwrap();
    let invoked = dir.path().join("invoked");
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else touch '{}'; fi\n",
            invoked.display()
        ),
    );
    let schema_err = with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            "wasm",
            fixture.consumer_dir.to_str().unwrap(),
            None,
            None,
            None,
            true,
            Some(&fixture.vendor_home),
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert!(!invoked.exists(), "schema mismatch must prevent emit spawn");
    assert!(schema_err.contains("schema version"), "{schema_err}");

    // 2. Rational rejection still fails on compact package HIR documents.
    let rat_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        rat_dir.path().join("faber.toml"),
        "[package]\nname = \"ratpkg\"\nversion = \"0.1.0\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        rat_dir.path().join("local.fab"),
        "+++\nlocale = \"en\"\n+++\n\nfn private_tenth() → rational {\n    return 0.1\n}\n\n@ public\nfn value() → signed {\n    return 1\n}\n",
    )
    .unwrap();
    std::fs::write(
        rat_dir.path().join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./local\" local\nmain {\n    print local.value()\n}\n",
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "wasm",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true, "package_compact_hir":true, "package_omit_local_providers":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    let rat_invoked = dir.path().join("rat_invoked");
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else touch '{}'; fi\n",
            rat_invoked.display()
        ),
    );
    let rat_err = with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
        emit_with_mode(
            "wasm",
            rat_dir.path().to_str().unwrap(),
            None,
            None,
            None,
            true,
            None,
            Tier::preparation_available,
            &canned_prepare,
        )
        .unwrap_err()
    });
    assert!(
        !rat_invoked.exists(),
        "rational package must be rejected before spawning plugin"
    );
    assert!(rat_err.contains("rational"), "{rat_err}");

    // 3. Standalone single-file emit bytes remain identical when plugin advertises package_compact_hir.
    let single_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        single_dir.path().join("dep.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn value() → signed { return 7 }\n",
    )
    .unwrap();
    let single_main = single_dir.path().join("main.fab");
    let single_source =
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./dep\" dep\nmain { print dep.value() }\n";
    std::fs::write(&single_main, single_source).unwrap();
    let standalone_doc = radix::services::emit_portable_hir_document(
        &radix::Config::default().with_target(radix::Target::HirFhir),
        single_main.to_str().unwrap(),
        single_source,
    )
    .unwrap()
    .text;

    let mut received_docs = Vec::new();
    for extra_caps in [
        "",
        r#", "package_compact_hir":true, "package_omit_local_providers":true"#,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let caps = caps_json(
            "wasm",
            &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
            &format!(r#", "supports_package":true{extra_caps}"#),
        );
        std::fs::write(dir.path().join("caps.json"), caps).unwrap();
        let received = dir.path().join("received.fab");
        write_executable(
            dir.path(),
            "faber-emit-wasm",
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cat > \"$MOCK_RECEIVED\"; echo ok; fi\n",
        );
        let standalone_prepare = |tier: Tier, _: &TierInput<'_>| {
            assert_eq!(tier, Tier::Hir);
            Ok(standalone_doc.clone())
        };
        with_mock_env(dir.path(), &received, None, |_| {
            emit_with_mode(
                "wasm",
                single_main.to_str().unwrap(),
                None,
                None,
                None,
                false,
                None,
                Tier::preparation_available,
                &standalone_prepare,
            )
            .unwrap();
        });
        received_docs.push(std::fs::read_to_string(&received).unwrap());
    }
    assert_eq!(received_docs[0], received_docs[1]);
    assert!(
        !hir_payload_is_single_line(&received_docs[1]),
        "standalone single-file emit must stay pretty even when plugin advertises package_compact_hir"
    );
}
