//! Unit tests for the opt-in v1 IR cache exact-hit driver helpers.

use super::*;

#[test]
fn env_opt_in_parses_truthy_and_falsy_values() {
    for raw in ["1", "true", "TRUE", " yes ", "On"] {
        assert!(
            ir_cache_requested_value(Some(raw)),
            "expected truthy: {raw:?}"
        );
    }
    for raw in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some("off"),
        Some("maybe"),
    ] {
        assert!(!ir_cache_requested_value(raw), "expected falsy: {raw:?}");
    }
}

#[test]
fn route_candidate_requires_wasm_package_without_library_cache_or_stdin() {
    assert!(is_v1_route_candidate("wasm", true, false, false, false));
    assert!(!is_v1_route_candidate("rust", true, false, false, false));
    assert!(!is_v1_route_candidate("wasm", false, false, false, false));
    assert!(!is_v1_route_candidate("wasm", true, true, false, false));
    assert!(!is_v1_route_candidate("wasm", true, false, true, false));
    assert!(!is_v1_route_candidate("wasm", true, false, false, true));
}

#[cfg(feature = "hir-fhir")]
fn sample_caps(omit: bool, compact: bool, rational: bool, schema: u32) -> Capabilities {
    let json = serde_json::json!({
        "protocol_version": 1,
        "target": "wasm",
        "supports_package": true,
        "supports_build": true,
        "output_extension": "wasm",
        "package_omit_local_providers": omit,
        "package_compact_hir": compact,
        "supports_rational": rational,
        "input_tiers": [{"tier": "hir", "schema_version": schema}]
    });
    serde_json::from_value(json).unwrap()
}

#[cfg(feature = "hir-fhir")]
#[test]
fn negotiated_capabilities_distinguish_layout_carriage_rational_and_schema() {
    let base = build_negotiated_capabilities("wasm", &sample_caps(true, false, false, 161));
    let compact = build_negotiated_capabilities("wasm", &sample_caps(true, true, false, 161));
    let full = build_negotiated_capabilities("wasm", &sample_caps(false, false, false, 161));
    let rational = build_negotiated_capabilities("wasm", &sample_caps(true, false, true, 161));
    let schema = build_negotiated_capabilities("wasm", &sample_caps(true, false, false, 162));

    assert_ne!(base.digest(), compact.digest());
    assert_ne!(base.digest(), full.digest());
    assert_ne!(base.digest(), rational.digest());
    assert_ne!(base.digest(), schema.digest());
    assert_eq!(
        base.digest(),
        build_negotiated_capabilities("wasm", &sample_caps(true, false, false, 161)).digest()
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn try_serve_exact_hit_rejects_full_carriage_without_creating_store() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"fullpkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(src.join("main.fab"), "+++\nlocale = \"en\"\n+++\nmain {}\n").unwrap();

    let caps = sample_caps(false, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let outcome = try_serve_exact_hit(&ExactHitContext {
        input: pkg.to_str().unwrap(),
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    });
    match outcome {
        ExactHitLookup::Miss { reason } => {
            assert!(reason.contains("full provider carriage"), "{reason}");
        }
        _ => panic!("expected Miss for full carriage"),
    }
    assert!(!cache_store_root(&pkg).exists());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn diamond_with_norma_console_publishes_and_serves_hit() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"diamond\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("shared.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → int { return 2 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn left_val() → int { return shared.base() + 1 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn right_val() → int { return shared.base() + 3 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./left\" let left\nimport from \"./right\" let right\nimport from \"norma:console\" let console\nmain {\n  let int total ← left.left_val() + right.right_val()\n  console.print(\"§\"(total))\n}\n",
    )
    .unwrap();

    let caps = sample_caps(true, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let pre = snapshot_pre_prepare(pkg.to_str().unwrap(), PackageRouteKind::Emit, &caps, None);
    assert!(pre.is_some());
    let mut capture = PreparedCacheCapture::empty_placeholder();
    let temp = super::super::emitter_package::prepare_with_options_and_cache(
        pkg.to_str().unwrap(),
        None,
        true,
        caps.host_float_widen,
        None,
        None,
        None,
        None,
        false,
        "wasm",
        caps.supports_rational,
        super::super::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
        super::super::emitter_package::PackageHirLayout::Pretty,
        Some(&mut capture),
    )
    .unwrap();
    finalize_initial_snapshot(&mut capture, pre.as_ref(), PackageRouteKind::Emit, &caps);
    let published =
        publish_after_cold_prepare_checked(temp.path(), PackageRouteKind::Emit, &caps, &capture);
    assert!(
        published.is_ok(),
        "expected cold publish to succeed: {:?}",
        published.err()
    );

    let hit = try_serve_exact_hit(&ExactHitContext {
        input: pkg.to_str().unwrap(),
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    });
    assert!(
        matches!(hit, ExactHitLookup::Hit(_)),
        "expected warm exact hit"
    );
}
