//! Opt-in experimental BFAB v1 package HIR negotiation tests (#354).

#[cfg(all(unix, feature = "hir-fhir"))]
use super::*;

#[cfg(all(unix, feature = "hir-fhir"))]
struct CapturedPackage {
    metadata: serde_json::Value,
    envelope: radix_hir_fhir::emitter_package::EmitterPackage,
    files: std::collections::BTreeMap<String, Vec<u8>>,
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn capture_bfab_dispatch(
    fixture: &DiamondFixture,
    target: &str,
    extra_caps: &str,
    experimental_bfab_env: Option<&str>,
) -> CapturedPackage {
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
        let prev = std::env::var_os("FABER_EXPERIMENTAL_BFAB");
        match experimental_bfab_env {
            Some(val) => unsafe { std::env::set_var("FABER_EXPERIMENTAL_BFAB", val) },
            None => unsafe { std::env::remove_var("FABER_EXPERIMENTAL_BFAB") },
        }
        let res = emit_with_mode(
            target,
            fixture.consumer_dir.to_str().unwrap(),
            None,
            Some(&output),
            None,
            true,
            Some(&fixture.vendor_home),
            Tier::preparation_available,
            &canned_prepare,
        );
        match prev {
            Some(val) => unsafe { std::env::set_var("FABER_EXPERIMENTAL_BFAB", val) },
            None => unsafe { std::env::remove_var("FABER_EXPERIMENTAL_BFAB") },
        }
        res.unwrap();
    });

    let metadata_bytes = std::fs::read(capture.join("package.json")).unwrap();
    let metadata: serde_json::Value = serde_json::from_slice(&metadata_bytes).unwrap();
    let envelope: radix_hir_fhir::emitter_package::EmitterPackage =
        serde_json::from_value(metadata.clone()).unwrap();
    envelope.validate().unwrap();

    let mut files = std::collections::BTreeMap::new();
    for module in &envelope.modules {
        let bytes = std::fs::read(capture.join(&module.document)).unwrap();
        files.insert(module.document.clone(), bytes);
    }
    CapturedPackage {
        metadata,
        envelope,
        files,
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn decode_bfab_module_hir(bytes: &[u8]) -> radix_hir_fhir::HirArtifact {
    assert_eq!(
        handroll::bfab::guard_text_signing_v1(bytes)
            .unwrap_err()
            .kind,
        handroll::bfab::BfabErrorKind::SignedBinaryForbidden
    );
    let sec = handroll::bfab::decode_sexp_section_by_name(
        bytes,
        "hir",
        &handroll::bfab::BfabLimits::default(),
    )
    .unwrap()
    .expect("hir section present");
    assert_eq!(sec.entry.tier_schema_version, HIR_SCHEMA);
    let text = sec.root.to_string_compact();
    radix_hir_fhir::decode_sexp(&text).unwrap()
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn decode_text_module_hir(bytes: &[u8]) -> radix_hir_fhir::HirArtifact {
    let text = std::str::from_utf8(bytes).unwrap();
    let split = radix::module::driver::split_frontmatter(text).unwrap();
    radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap()
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn bfab_four_way_host_plugin_matrix_and_carriage_independence() {
    let params = DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    };
    let fixture = generate_shared_import_diamond(params);
    let analyzed = analyze_diamond_package(&fixture);
    let selection =
        crate::commands::emitter_package::select_local_provider_edges(&analyzed).unwrap();

    // 4-way host x plugin matrix (default opt-out vs FABER_EXPERIMENTAL_BFAB=1;
    // old plugin without package_bfab_versions vs new plugin with [1]).
    let old_host_old_plugin =
        capture_bfab_dispatch(&fixture, "wasm", r#", "package_compact_hir":true"#, None);
    let old_host_new_plugin = capture_bfab_dispatch(
        &fixture,
        "wasm",
        r#", "package_compact_hir":true, "package_bfab_versions":[1]"#,
        None,
    );
    let new_host_old_plugin = capture_bfab_dispatch(
        &fixture,
        "wasm",
        r#", "package_compact_hir":true"#,
        Some("1"),
    );
    let new_host_future_plugin = capture_bfab_dispatch(
        &fixture,
        "wasm",
        r#", "package_compact_hir":true, "package_bfab_versions":[2,99]"#,
        Some("1"),
    );
    let bfab_full = capture_bfab_dispatch(
        &fixture,
        "wasm",
        r#", "package_compact_hir":true, "package_omit_local_providers":false, "package_bfab_versions":[2,1]"#,
        Some("1"),
    );
    let bfab_reduced = capture_bfab_dispatch(
        &fixture,
        "wasm",
        r#", "package_compact_hir":true, "package_omit_local_providers":true, "package_bfab_versions":[1]"#,
        Some("1"),
    );
    let text_full = capture_bfab_dispatch(
        &fixture,
        "wasm",
        r#", "package_compact_hir":true, "package_omit_local_providers":false"#,
        None,
    );
    let text_reduced = capture_bfab_dispatch(
        &fixture,
        "wasm",
        r#", "package_compact_hir":true, "package_omit_local_providers":true"#,
        None,
    );

    // Non-BFAB cases stay strictly on flat .fab text without hir_encoding fields.
    for (label, cap) in [
        ("old_host_old_plugin", &old_host_old_plugin),
        ("old_host_new_plugin", &old_host_new_plugin),
        ("new_host_old_plugin", &new_host_old_plugin),
        ("new_host_future_plugin", &new_host_future_plugin),
    ] {
        assert!(cap.metadata.get("hir_encoding").is_none(), "{label}");
        assert!(cap.metadata.get("hir_bfab_version").is_none(), "{label}");
        for m in &cap.envelope.modules {
            assert!(
                m.document.ends_with(".fab") && !m.document.contains('/'),
                "{label}: {}",
                m.document
            );
            assert!(
                !cap.files[&m.document].starts_with(handroll::bfab::MAGIC),
                "{label}: unexpected BFAB magic"
            );
        }
    }

    // Negotiated BFAB cases emit flat .bfab files with explicit version metadata.
    for (label, cap) in [("bfab_full", &bfab_full), ("bfab_reduced", &bfab_reduced)] {
        assert_eq!(cap.metadata["hir_encoding"], "bfab", "{label}");
        assert_eq!(cap.metadata["hir_bfab_version"], 1, "{label}");
        for m in &cap.envelope.modules {
            assert!(
                m.document.ends_with(".bfab") && !m.document.contains('/'),
                "{label}: {}",
                m.document
            );
            assert!(
                cap.files[&m.document].starts_with(handroll::bfab::MAGIC),
                "{label}: missing BFAB magic"
            );
        }
    }

    // Full and reduced BFAB match compact text exactly on every module.
    let by_source = |cap: &CapturedPackage, is_bfab: bool| {
        cap.envelope
            .modules
            .iter()
            .map(|m| {
                let bytes = &cap.files[&m.document];
                let artifact = if is_bfab {
                    decode_bfab_module_hir(bytes)
                } else {
                    decode_text_module_hir(bytes)
                };
                (m.source.clone(), artifact)
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };

    let tf = by_source(&text_full, false);
    let tr = by_source(&text_reduced, false);
    let bf = by_source(&bfab_full, true);
    let br = by_source(&bfab_reduced, true);

    for source in tf.keys() {
        assert_eq!(
            radix_hir_fhir::encode_sexp_compact(&bf[source]).unwrap(),
            radix_hir_fhir::encode_sexp_compact(&tf[source]).unwrap(),
            "bfab+full must match compact+full for {source}"
        );
        assert_eq!(
            radix_hir_fhir::encode_sexp_compact(&br[source]).unwrap(),
            radix_hir_fhir::encode_sexp_compact(&tr[source]).unwrap(),
            "bfab+reduced must match compact+reduced for {source}"
        );
        if let Some(omittable) = selection.omittable_spellings(source) {
            for spelling in omittable.keys() {
                assert!(bf[source].provider_units.contains_key(spelling));
                assert!(!br[source].provider_units.contains_key(spelling));
            }
        }
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn bfab_preserves_schema_mismatch_rational_and_standalone_invariance() {
    let fixture = generate_shared_import_diamond(DiamondFixtureParams {
        fan_out: 2,
        cross_links: 0,
        body_lines: 0,
    });

    // 1. Schema mismatch fails closed before invoking plugin even with BFAB opt-in.
    let dir = tempfile::tempdir().unwrap();
    let bad_caps = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"package_bfab_versions":[1],"package_omit_local_providers":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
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
        unsafe { std::env::set_var("FABER_EXPERIMENTAL_BFAB", "1") };
        let res = emit_with_mode(
            "wasm",
            fixture.consumer_dir.to_str().unwrap(),
            None,
            None,
            None,
            true,
            Some(&fixture.vendor_home),
            Tier::preparation_available,
            &canned_prepare,
        );
        unsafe { std::env::remove_var("FABER_EXPERIMENTAL_BFAB") };
        res.unwrap_err()
    });
    assert!(!invoked.exists(), "schema mismatch must prevent emit spawn");
    assert!(schema_err.contains("schema version"), "{schema_err}");

    // 2. Rational rejection still fails before plugin spawn with BFAB opt-in.
    let rat_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        rat_dir.path().join("faber.toml"),
        "[package]\nname = \"ratpkg\"\nversion = \"0.1.0\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        rat_dir.path().join("local.fab"),
        "+++\nlocale = \"en\"\n+++\n\nfn private_tenth() → rational {\n    return 0.1\n}\n\n@ public\nfn value() → int {\n    return 1\n}\n",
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
        r#", "supports_package":true, "package_bfab_versions":[1], "package_omit_local_providers":true"#,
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
        unsafe { std::env::set_var("FABER_EXPERIMENTAL_BFAB", "1") };
        let res = emit_with_mode(
            "wasm",
            rat_dir.path().to_str().unwrap(),
            None,
            None,
            None,
            true,
            None,
            Tier::preparation_available,
            &canned_prepare,
        );
        unsafe { std::env::remove_var("FABER_EXPERIMENTAL_BFAB") };
        res.unwrap_err()
    });
    assert!(
        !rat_invoked.exists(),
        "rational package must be rejected before spawning plugin"
    );
    assert!(rat_err.contains("rational"), "{rat_err}");

    // 3. Standalone single-file emit stays text even with FABER_EXPERIMENTAL_BFAB=1.
    let single_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        single_dir.path().join("dep.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn value() → int { return 7 }\n",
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

    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "wasm",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true, "package_bfab_versions":[1], "package_compact_hir":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else cat > \"$MOCK_RECEIVED\"; echo ok; fi\n",
    );
    let standalone_prepare = |tier: Tier, _: &TierInput<'_>| {
        assert_eq!(tier, Tier::Hir);
        Ok(standalone_doc.clone())
    };
    let mut received_docs = Vec::new();
    for env_val in [None, Some("1")] {
        let received = dir.path().join(if env_val.is_some() {
            "received_optin.fab"
        } else {
            "received_default.fab"
        });
        with_mock_env(dir.path(), &received, None, |_| {
            match env_val {
                Some(v) => unsafe { std::env::set_var("FABER_EXPERIMENTAL_BFAB", v) },
                None => unsafe { std::env::remove_var("FABER_EXPERIMENTAL_BFAB") },
            }
            let res = emit_with_mode(
                "wasm",
                single_main.to_str().unwrap(),
                None,
                None,
                None,
                false,
                None,
                Tier::preparation_available,
                &standalone_prepare,
            );
            unsafe { std::env::remove_var("FABER_EXPERIMENTAL_BFAB") };
            res.unwrap();
        });
        let received_bytes = std::fs::read(&received).unwrap();
        assert!(!received_bytes.starts_with(handroll::bfab::MAGIC));
        received_docs.push(received_bytes);
    }
    assert_eq!(received_docs[0], received_docs[1]);
}
