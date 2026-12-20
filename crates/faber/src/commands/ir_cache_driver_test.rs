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

#[cfg(feature = "hir-fhir")]
fn prepare_simple_pkg(
    pkg: &Path,
    library_home: Option<&Path>,
) -> (
    tempfile::TempDir,
    PrePrepareSnapshot,
    PreparedCacheCapture,
    Capabilities,
) {
    let caps = sample_caps(true, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let pre = snapshot_pre_prepare(
        pkg.to_str().unwrap(),
        PackageRouteKind::Emit,
        &caps,
        library_home,
    )
    .expect("pre-prepare snapshot");
    let mut capture = PreparedCacheCapture::empty_placeholder();
    let temp = super::super::emitter_package::prepare_with_options_and_cache(
        pkg.to_str().unwrap(),
        library_home,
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
    .expect("prepare package");
    (temp, pre, capture, caps)
}

#[cfg(feature = "hir-fhir")]
fn write_minimal_en_pkg(pkg: &Path, main_source: &str) {
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"sample\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(src.join("main.fab"), main_source).unwrap();
}

#[cfg(feature = "hir-fhir")]
#[test]
fn publish_rejects_tampered_module_bytes_after_prepare() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_minimal_en_pkg(&pkg, "+++\nlocale = \"en\"\n+++\nmain {}\n");

    let (temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, None);
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    assert!(capture.initial_input.is_some());

    // Simulate a mutating plugin modifying the staged module document.
    let doc_path = temp.path().join(&capture.modules[0].document);
    let mut bytes = std::fs::read(&doc_path).unwrap();
    bytes.push(b'\n');
    bytes.push(b' ');
    std::fs::write(&doc_path, &bytes).unwrap();

    let err =
        publish_after_cold_prepare_checked(temp.path(), PackageRouteKind::Emit, &caps, &capture)
            .expect_err("tampered module bytes must be rejected");
    assert!(
        err.contains("length mismatch") || err.contains("digest mismatch"),
        "{err}"
    );
    assert!(!cache_store_root(&pkg).exists());
}

#[cfg(all(feature = "hir-fhir", unix))]
#[test]
fn publish_rejects_symlinked_module_document_after_prepare() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_minimal_en_pkg(&pkg, "+++\nlocale = \"en\"\n+++\nmain {}\n");

    let (temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, None);
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    assert!(capture.initial_input.is_some());

    let doc_path = temp.path().join(&capture.modules[0].document);
    let outside = dir.path().join("outside.fab");
    std::fs::copy(&doc_path, &outside).unwrap();
    // Replace via rename of a symlink over the staged document without using `remove_file`.
    let link_tmp = temp.path().join("symlink-tmp");
    std::os::unix::fs::symlink(&outside, &link_tmp).unwrap();
    std::fs::rename(&link_tmp, &doc_path).unwrap();

    let err =
        publish_after_cold_prepare_checked(temp.path(), PackageRouteKind::Emit, &caps, &capture)
            .expect_err("symlinked module document must be rejected");
    assert!(err.contains("symlink"), "{err}");
    assert!(!cache_store_root(&pkg).exists());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn publish_rejects_missing_expected_digest() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_minimal_en_pkg(&pkg, "+++\nlocale = \"en\"\n+++\nmain {}\n");

    let (temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, None);
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    capture.modules[0].expected_digest = None;

    let err =
        publish_after_cold_prepare_checked(temp.path(), PackageRouteKind::Emit, &caps, &capture)
            .expect_err("missing pre-plugin digest must be rejected");
    assert!(err.contains("missing pre-plugin payload digest"), "{err}");
    assert!(!cache_store_root(&pkg).exists());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn finalize_initial_snapshot_rejects_template_drift() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let tpl = dir.path().join("tpl");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::create_dir_all(&tpl).unwrap();
    std::fs::write(
        tpl.join("helper.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn v() → int { return 1 }\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"tplpkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[paths.templates]\next = \"../tpl\"\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {}\n",
    )
    .unwrap();

    let (_temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, None);
    // Simulate drift in a template-mounted directory outside `src/` during analysis.
    std::fs::write(
        tpl.join("helper.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn v() → int { return 2 }\n",
    )
    .unwrap();
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    assert!(
        capture.initial_input.is_none(),
        "template drift must abort initial snapshot"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn finalize_initial_snapshot_rejects_locale_pack_drift() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    let real_la_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locale/la");
    let mut pack_text =
        std::fs::read_to_string(real_la_dir.join("pack.toml")).expect("read locale/la/pack.toml");
    std::fs::create_dir_all(pkg.join("exemplars")).unwrap();
    std::fs::copy(
        real_la_dir.join("exemplars/salve-munde.la.fab"),
        pkg.join("exemplars/salve-munde.la.fab"),
    )
    .unwrap();
    std::fs::write(pkg.join("custom.toml"), &pack_text).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"localepkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[locale]\nlocale = \"la\"\npack = \"custom.toml\"\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {}\n",
    )
    .unwrap();

    let (_temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, None);
    pack_text.push_str("\n# mid-preparation locale pack drift\n");
    std::fs::write(pkg.join("custom.toml"), &pack_text).unwrap();
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    assert!(
        capture.initial_input.is_none(),
        "locale pack drift must abort initial snapshot"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn finalize_initial_snapshot_rejects_search_root_inventory_drift() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    write_minimal_en_pkg(&pkg, "+++\nlocale = \"en\"\n+++\nmain {}\n");

    let (_temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, Some(&home));
    std::fs::create_dir_all(home.join("shadow")).unwrap();
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    assert!(
        capture.initial_input.is_none(),
        "search_roots inventory drift must abort initial snapshot"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn finalize_initial_snapshot_rejects_external_library_content_drift() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let home = dir.path().join("home");
    let ext = home.join("extlib/src");
    let sub = home.join("sublib/src");
    std::fs::create_dir_all(&ext).unwrap();
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(
        home.join("extlib/faber.toml"),
        "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n[library]\nprovider = \"extlib\"\n",
    )
    .unwrap();
    std::fs::write(
        ext.join("badge.fab"),
        "+++\nlocale = \"en\"\n+++\nimport from \"sublib:token\" let token\n@ public\nfn val() → int { return token.n() }\n",
    )
    .unwrap();
    std::fs::write(
        home.join("sublib/faber.toml"),
        "[package]\nname = \"sublib\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n[library]\nprovider = \"sublib\"\n",
    )
    .unwrap();
    std::fs::write(
        sub.join("token.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn n() → int { return 1 }\n",
    )
    .unwrap();
    write_minimal_en_pkg(
        &pkg,
        "+++\nlocale = \"en\"\n+++\nimport from \"extlib:badge\" let badge\nmain {\n  let int x ← badge.val()\n}\n",
    );

    let (_temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, Some(&home));
    std::fs::write(
        sub.join("token.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn n() → int { return 2 }\n",
    )
    .unwrap();
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    assert!(
        capture.initial_input.is_none(),
        "transitive library content drift must abort initial snapshot"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn build_effective_policy_includes_wire_shape_hash() {
    let caps = sample_caps(true, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let config = radix::Config::default();
    let policy =
        build_effective_policy(PackageRouteKind::Emit, "balbus", &caps, &config).expect("policy");
    let expected = Sha256Hex::of_bytes(
        format!(
            "hir-fhir-schema-v{}:shape={:016x}:compact={}",
            radix_hir_fhir::SCHEMA_VERSION,
            radix_hir_fhir::wire_shape_hash(),
            caps.package_compact_hir
        )
        .as_bytes(),
    );
    let legacy_without_shape = Sha256Hex::of_bytes(
        format!(
            "hir-fhir-schema-v{}:compact={}",
            radix_hir_fhir::SCHEMA_VERSION,
            caps.package_compact_hir
        )
        .as_bytes(),
    );
    assert_eq!(policy.tier_lowering.wire_shape_digest, expected);
    assert_ne!(policy.tier_lowering.wire_shape_digest, legacy_without_shape);
}
