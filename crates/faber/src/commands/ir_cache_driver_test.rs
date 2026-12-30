//! Unit tests for the IR cache exact-hit driver helpers.

use super::*;

#[test]
fn route_candidate_requires_wasm_package_without_library_cache_stdin_or_tests() {
    assert!(is_v1_route_candidate(
        "wasm", true, false, false, false, false
    ));
    assert!(!is_v1_route_candidate(
        "rust", true, false, false, false, false
    ));
    assert!(!is_v1_route_candidate(
        "wasm", false, false, false, false, false
    ));
    assert!(!is_v1_route_candidate(
        "wasm", true, true, false, false, false
    ));
    assert!(!is_v1_route_candidate(
        "wasm", true, false, true, false, false
    ));
    assert!(!is_v1_route_candidate(
        "wasm", true, false, false, true, false
    ));
    assert!(!is_v1_route_candidate(
        "wasm", true, false, false, false, true
    ));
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
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → signed { return 2 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn left_val() → signed { return shared.base() + 1 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn right_val() → signed { return shared.base() + 3 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./left\" let left\nimport from \"./right\" let right\nimport from \"norma:console\" let console\nmain {\n  let signed total ← left.left_val() + right.right_val()\n  console.print(\"§\"(total))\n}\n",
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
        false,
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
    let published = publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    );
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
        false,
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

    let err = publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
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

    let err = publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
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

    let err = publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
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
        "+++\nlocale = \"en\"\n+++\n@ public\nfn v() → signed { return 1 }\n",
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
        "+++\nlocale = \"en\"\n+++\n@ public\nfn v() → signed { return 2 }\n",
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
        "+++\nlocale = \"en\"\n+++\nimport from \"sublib:token\" let token\n@ public\nfn val() → signed { return token.n() }\n",
    )
    .unwrap();
    std::fs::write(
        home.join("sublib/faber.toml"),
        "[package]\nname = \"sublib\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n[library]\nprovider = \"sublib\"\n",
    )
    .unwrap();
    std::fs::write(
        sub.join("token.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn n() → signed { return 1 }\n",
    )
    .unwrap();
    write_minimal_en_pkg(
        &pkg,
        "+++\nlocale = \"en\"\n+++\nimport from \"extlib:badge\" let badge\nmain {\n  let signed x ← badge.val()\n}\n",
    );

    let (_temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, Some(&home));
    std::fs::write(
        sub.join("token.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn n() → signed { return 2 }\n",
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

#[cfg(feature = "hir-fhir")]
#[test]
fn ensure_publish_budget_deduplicates_and_runs_gc_before_refusing() {
    let dir = tempfile::tempdir().unwrap();
    let store = GenerationStore::new(dir.path().join("store"));
    let pkg = PackageInstanceId::new("budgetpkg", "0.1.0", "root").unwrap();

    let make_rec = |source: &str, seed: &[u8], payload: &[u8]| {
        let (digest, _) = store
            .publish_blob_bytes(payload, PayloadEncoding::Text)
            .unwrap();
        let profile = TierProfile {
            schema_version: 1,
            provider_carriage: ProviderCarriageMode::IncludeCarried,
            policy: TierPolicy::Hir {
                host_float_widen: false,
                init_mode: HirInitMode::Eager,
            },
        };
        radix::program::ir_cache::ModuleArtifactRecord {
            module: LogicalModuleId::new(pkg.clone(), source).unwrap(),
            display_name: None,
            tier: ArtifactTier::Hir,
            profile,
            derivation_key: radix::program::ir_cache::DerivationKey::parse(
                "k",
                Sha256Hex::of_bytes(seed).as_str(),
            )
            .unwrap(),
            payload_digest: digest,
            metadata_digest: None,
        }
    };
    let make_gen = |seed: &[u8], rec: radix::program::ir_cache::ModuleArtifactRecord| {
        radix::program::ir_cache::GenerationManifest::build(
            pkg.clone(),
            radix::program::ir_cache::EntryMetadata {
                entry_module: Some(rec.module.clone()),
                edition: "balbus".to_owned(),
                package_kind: Some("bin".to_owned()),
            },
            Sha256Hex::of_bytes(seed),
            vec![rec],
            Vec::new(),
        )
        .unwrap()
    };

    // Commit a stale generation first, then overwrite head with a small live generation.
    let stale_payload = vec![b's'; 4096];
    let stale_rec = make_rec("src/main.fab", b"stale", &stale_payload);
    let stale_gen = make_gen(b"stale-inputs", stale_rec.clone());
    store.commit_generation(&stale_gen).unwrap();

    let live_payload = vec![b'l'; 128];
    let live_rec = make_rec("src/main.fab", b"live", &live_payload);
    let live_gen = make_gen(b"live-inputs", live_rec.clone());
    store.commit_generation(&live_gen).unwrap();

    let bytes_with_stale = measure_store_bytes_if_exists(store.root()).unwrap();
    let incoming_new = PayloadDigest::compute(&vec![b'n'; 2048], PayloadEncoding::Text);

    // 1. Deduplication: re-publishing an already-present blob at exact store size is allowed.
    let exact_budget = StorageBudget::new(bytes_with_stale, std::time::Duration::from_secs(0));
    assert!(ensure_publish_budget(&store, exact_budget, 0, [&live_rec.payload_digest]).is_ok());

    // 2. Over budget with stale generation: GC reclaims stale gen/blob and allows new publish.
    assert!(ensure_publish_budget(&store, exact_budget, 0, [&incoming_new]).is_ok());
    let stale_blob_path = store
        .blobs()
        .blob_path(&stale_rec.payload_digest.sha256)
        .unwrap();
    assert!(
        !stale_blob_path.exists(),
        "stale unreferenced blob must be collected before accepting new publish"
    );

    // 3. Still over budget after GC (live head alone exceeds budget): refuses cleanly.
    let bytes_after_gc = measure_store_bytes_if_exists(store.root()).unwrap();
    let tiny_budget = StorageBudget::new(
        bytes_after_gc.saturating_sub(1),
        std::time::Duration::from_secs(0),
    );
    let err = ensure_publish_budget(&store, tiny_budget, 0, [&incoming_new])
        .expect_err("must refuse when store still exceeds budget after GC");
    assert_eq!(err, "cache storage budget exceeded");

    // 4. Sibling outputs/ bytes count toward the same budget and trigger GC before refusing.
    let extra_budget = StorageBudget::new(bytes_after_gc + 512, std::time::Duration::from_secs(0));
    let err_with_extra = ensure_publish_budget(&store, extra_budget, 1024, [&incoming_new])
        .expect_err("must account for sibling outputs bytes");
    assert_eq!(err_with_extra, "cache storage budget exceeded");
}

#[cfg(feature = "hir-fhir")]
#[test]
fn try_serve_exact_hit_checks_metadata_before_reading_module_blobs() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_minimal_en_pkg(&pkg, "+++\nlocale = \"en\"\n+++\nmain {}\n");

    let (temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, None);
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
    .expect("cold publish succeeds");

    // Corrupt the cached module blob (NOT the admission record blob).
    let store = GenerationStore::for_v2_route(
        cache_store_root(&pkg),
        radix::program::ir_cache::V2HeadRoute::wasm_emit(),
    );
    let main_digest = capture.modules[0]
        .expected_digest
        .as_ref()
        .expect("main digest")
        .sha256
        .clone();
    let blob_path = store.blobs().blob_path(&main_digest).unwrap();
    std::fs::write(&blob_path, b"corrupted module bytes").unwrap();

    // On a live-input miss, exact-hit evaluation must fail on input mismatch WITHOUT reading the
    // corrupt module blob.
    std::fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n  let signed x ← 1\n}\n",
    )
    .unwrap();
    match try_serve_exact_hit(&ExactHitContext {
        input: pkg.to_str().unwrap(),
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    }) {
        ExactHitLookup::Miss { reason } => {
            assert!(
                !reason.contains("failed verification"),
                "miss must short-circuit on metadata before reading module blobs, got: {reason}"
            );
        }
        _ => panic!("expected Miss on edited source"),
    }

    // Restore matching source: now metadata passes and staging MUST still fail closed on the
    // corrupt module blob.
    std::fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {}\n",
    )
    .unwrap();
    match try_serve_exact_hit(&ExactHitContext {
        input: pkg.to_str().unwrap(),
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    }) {
        ExactHitLookup::Miss { reason } => {
            assert!(
                reason.contains("failed verification"),
                "hit attempt must still reject corrupt module blob during staging, got: {reason}"
            );
        }
        _ => panic!("expected Miss on corrupt module blob"),
    }
}

#[cfg(feature = "hir-fhir")]
fn write_warning_diamond_package(root: &Path, complexity_budget: u32, extra_shared_lead: &str) {
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"warndiamond\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[check]\ncomplexity-budget = {complexity_budget}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        src.join("shared.fab"),
        format!(
            "{extra_shared_lead}+++\nlocale = \"en\"\n+++\n\n@ public\nfn base(signed n) → signed {{\n  mut signed out ← 2\n  if n ≻ 0 {{ out ← n + 1 }}\n  if n ≺ 0 {{ out ← n - 1 }}\n  return out\n}}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn left_val() → signed { return shared.base(2) + 1 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n@ public\nfn right_val() → signed { return shared.base(3) + 3 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./left\" let left\nimport from \"./right\" let right\nimport from \"norma:console\" let console\nmain {\n  let signed total ← left.left_val() + right.right_val()\n  console.print(\"§\"(total))\n}\n",
    )
    .unwrap();
}

#[cfg(feature = "hir-fhir")]
#[test]
fn warning_bearing_driver_differential_locales_deny_warnings_and_fail_closed() {
    use radix::module::diagnostics::{render_plain, render_plain_with_pack};
    use radix::module::driver::DiagnosticPolicy;

    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_warning_diamond_package(&pkg, 1, "");
    let pkg_str = pkg.to_str().unwrap();

    let en_pack = faber_cli::package::embedded_conversion_locale_pack("en").unwrap();
    let la_pack = faber_cli::package::embedded_conversion_locale_pack("la").unwrap();
    let base_config = build_analysis_config(&pkg, None);

    // Forced-clean reference analysis for plain, en, and la rendering.
    let clean = radix::program::analyze::analyze_package(
        &base_config,
        &pkg,
        &faber_cli::package::faber_analysis_seams(),
    )
    .unwrap();
    assert!(!clean.diagnostics.is_empty(), "expected W0046 warning");
    assert!(clean.diagnostics.iter().all(|d| !d.is_error()));
    assert!(
        clean.diagnostics.iter().any(|d| d.code == Some("W0046")),
        "expected W0046 diagnostic code"
    );
    let clean_plain: Vec<String> = clean.diagnostics.iter().map(render_plain).collect();
    let clean_en: Vec<String> = clean
        .diagnostics
        .iter()
        .map(|d| render_plain_with_pack(d, &en_pack).unwrap())
        .collect();
    let clean_la: Vec<String> = clean
        .diagnostics
        .iter()
        .map(|d| render_plain_with_pack(d, &la_pack).unwrap())
        .collect();
    assert_ne!(
        clean_en, clean_la,
        "en and la locale packs must render distinct warning text"
    );

    // Cold publish through driver helpers.
    let caps = sample_caps(true, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let pre = snapshot_pre_prepare(pkg_str, PackageRouteKind::Emit, &caps, None);
    assert!(pre.is_some());
    let mut capture = PreparedCacheCapture::empty_placeholder();
    let temp = super::super::emitter_package::prepare_with_options_and_cache(
        pkg_str,
        None,
        true,
        caps.host_float_widen,
        false,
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
    assert!(capture.warning_count > 0);
    assert!(
        capture.diagnostic_replay.is_some(),
        "warning-bearing cold capture must attach DiagnosticReplayRecord"
    );
    finalize_initial_snapshot(&mut capture, pre.as_ref(), PackageRouteKind::Emit, &caps);
    let published = publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
    .expect("warning-bearing publish should succeed with replay record");

    // 1. Warm exact hit renders pack-less plain warnings identically to clean.
    let ctx = ExactHitContext {
        input: pkg_str,
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    };
    let served_plain = match try_serve_exact_hit(&ctx) {
        ExactHitLookup::Hit(served) => served,
        ExactHitLookup::Miss { reason } => {
            panic!("expected warm exact hit for warning-bearing package, got miss: {reason}");
        }
        ExactHitLookup::Collision(f) => panic!("unexpected collision: {}", f.message),
        ExactHitLookup::DiagnosticFailure(f) => panic!("unexpected diag failure: {}", f.message),
    };
    assert_eq!(served_plain.rendered_diagnostics, clean_plain);

    // 2. Locale switch en -> la replays fresh localized warnings with zero stale English prose.
    let ExactHitLookup::Hit(served_en) =
        try_serve_exact_hit_with_config(&ctx, &base_config, Some(&en_pack))
    else {
        panic!("expected exact hit with en pack");
    };
    assert_eq!(served_en.rendered_diagnostics, clean_en);

    let ExactHitLookup::Hit(served_la) =
        try_serve_exact_hit_with_config(&ctx, &base_config, Some(&la_pack))
    else {
        panic!("expected exact hit with la pack");
    };
    assert_eq!(served_la.rendered_diagnostics, clean_la);
    assert_ne!(
        served_la.rendered_diagnostics,
        served_en.rendered_diagnostics
    );

    // 3. --deny-warnings: exact-hit lookup fails closed on policy digest mismatch, and policy
    // replay promotes cached W0046 warnings to Severity::Error matching clean deny-warnings.
    let deny_config = base_config
        .clone()
        .with_diagnostic_policy(DiagnosticPolicy::deny_warnings());
    assert!(
        matches!(
            try_serve_exact_hit_with_config(&ctx, &deny_config, Some(&en_pack)),
            ExactHitLookup::Miss { .. }
        ),
        "deny-warnings policy transition must never silently serve a warning-only exact hit"
    );

    let mut clean_deny_diags = radix::program::analyze::analyze_package(
        &deny_config,
        &pkg,
        &faber_cli::package::faber_analysis_seams(),
    )
    .unwrap()
    .diagnostics;
    radix::program::analyze::apply_remaining_diagnostic_policy(
        &mut clean_deny_diags,
        &deny_config.diagnostic_policy,
    );
    let clean_deny_en: Vec<String> = clean_deny_diags
        .iter()
        .map(|d| render_plain_with_pack(d, &en_pack).unwrap())
        .collect();
    let promoted = replay_cached_diagnostics_under_policy(
        &pkg,
        PackageRouteKind::Emit,
        &deny_config,
        Some(&en_pack),
    )
    .expect("policy replay succeeds")
    .expect("replay bundle present");
    assert!(promoted.has_errors);
    assert_eq!(
        promoted.error_count,
        clean_deny_diags.iter().filter(|d| d.is_error()).count()
    );
    assert_eq!(promoted.warning_count, 0);
    assert_eq!(promoted.rendered_plain, clean_deny_en);

    // 4. Error-bearing capture and incomplete replay capture are strictly refused.
    let mut err_capture = PreparedCacheCapture::empty_placeholder();
    err_capture.error_count = 1;
    err_capture.warning_count = 0;
    err_capture.hir_validated = true;
    assert!(
        publish_after_cold_prepare_checked(
            temp.path(),
            PackageRouteKind::Emit,
            &caps,
            &err_capture,
            CacheControlMode::Enabled,
        )
        .is_err()
    );

    let mut no_replay_capture = PreparedCacheCapture::empty_placeholder();
    no_replay_capture.error_count = 0;
    no_replay_capture.warning_count = 1;
    no_replay_capture.hir_validated = true;
    no_replay_capture.diagnostic_replay = None;
    assert!(
        publish_after_cold_prepare_checked(
            temp.path(),
            PackageRouteKind::Emit,
            &caps,
            &no_replay_capture,
            CacheControlMode::Enabled,
        )
        .is_err()
    );

    // 5. Coordinate shift (leading blank line) misses fail-closed.
    write_warning_diamond_package(&pkg, 1, "\n");
    assert!(matches!(
        try_serve_exact_hit(&ctx),
        ExactHitLookup::Miss { .. }
    ));

    // Restore original source, then corrupt the diagnostic replay blob -> fail-closed miss.
    write_warning_diamond_package(&pkg, 1, "");
    assert!(matches!(try_serve_exact_hit(&ctx), ExactHitLookup::Hit(_)));
    let store = GenerationStore::for_v2_route(
        cache_store_root(&pkg),
        radix::program::ir_cache::V2HeadRoute::wasm_emit(),
    );
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = load_validated_package_metadata(&pinned).unwrap();
    let replay_digest = meta
        .admission_record
        .diagnostic_replay_digest
        .clone()
        .expect("diagnostic replay digest persisted");
    drop(pinned);
    let _ = published;
    let shard = &replay_digest.sha256.as_str()[..2];
    let blob_path = cache_store_root(&pkg)
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", replay_digest.sha256));
    std::fs::write(&blob_path, b"corrupt-json").unwrap();
    assert!(matches!(
        try_serve_exact_hit(&ctx),
        ExactHitLookup::Miss { .. }
    ));
}

#[cfg(feature = "hir-fhir")]
fn write_extlib_provider(home: &Path, body: &str) {
    let ext = home.join("extlib/src");
    std::fs::create_dir_all(&ext).unwrap();
    std::fs::write(
        home.join("extlib/faber.toml"),
        "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n[library]\nprovider = \"extlib\"\n",
    )
    .unwrap();
    std::fs::write(ext.join("badge.fab"), body).unwrap();
}

#[cfg(feature = "hir-fhir")]
fn write_comptime_chain_package(
    root: &Path,
    leaf_expr: &str,
    provider_body: &str,
    unrelated_val: i64,
) {
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"ctchain\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("helper.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn leaf() → signed {{ return {leaf_expr} }}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        src.join("provider.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\nimport from \"./helper\" let helper\n@ public\nfn compute() → signed {{ return {provider_body} }}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        src.join("fold.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./provider\" let provider\n@ public\nconst signed ANSWER = comptime {\n  return provider.compute()\n}\n",
    )
    .unwrap();
    std::fs::write(
        src.join("unrelated.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn untouched() → signed {{ return {unrelated_val} }}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./fold\" let fold\nimport from \"./unrelated\" let unrelated\nimport from \"norma:console\" let console\nconst signed TOP = fold.ANSWER + 1\nmain {\n  console.print(\"§\"(TOP + unrelated.untouched()))\n}\n",
    )
    .unwrap();
}

#[cfg(feature = "hir-fhir")]
#[test]
fn resolve_norma_identity_is_path_independent_across_homes() {
    let dir = tempfile::tempdir().unwrap();
    let home_a = dir.path().join("home-a");
    let home_b = dir.path().join("home-b");
    for home in [&home_a, &home_b] {
        let src = home.join("norma/src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(
            home.join("norma/faber.toml"),
            "[package]\nname = \"norma\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n[library]\nprovider = \"norma\"\n",
        )
        .unwrap();
        std::fs::write(
            src.join("io.fab"),
            "+++\nlocale = \"en\"\n+++\n@ public\nfn ok() → signed { return 1 }\n",
        )
        .unwrap();
    }

    let id_a = resolve_norma_identity(&LibraryResolver::new(&home_a)).expect("norma id a");
    let id_b = resolve_norma_identity(&LibraryResolver::new(&home_b)).expect("norma id b");
    assert_eq!(id_a, id_b);
    assert_eq!(id_a.source_id, "home");

    std::fs::write(
        home_b.join("norma/src/io.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn ok() → signed { return 2 }\n",
    )
    .unwrap();
    let id_b_mut = resolve_norma_identity(&LibraryResolver::new(&home_b)).expect("norma id b mut");
    assert_ne!(id_a.digest, id_b_mut.digest);
}

#[cfg(feature = "hir-fhir")]
#[test]
fn exact_hit_reuses_across_identical_homes_and_invalidates_on_change_or_collision() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let home_a = dir.path().join("home-a");
    let home_b = dir.path().join("home-b");
    let home_c = dir.path().join("home-c");

    let ext_v1 = "+++\nlocale = \"en\"\n+++\n@ public\nfn val() → signed { return 7 }\n";
    let ext_v2 = "+++\nlocale = \"en\"\n+++\n@ public\nfn val() → signed { return 9 }\n";
    write_extlib_provider(&home_a, ext_v1);
    write_extlib_provider(&home_b, ext_v1);
    write_extlib_provider(&home_c, ext_v2);

    write_minimal_en_pkg(
        &pkg,
        "+++\nlocale = \"en\"\n+++\nimport from \"extlib:badge\" let badge\nmain {\n  let signed x ← badge.val()\n}\n",
    );

    let (temp, pre, mut capture, caps) = prepare_simple_pkg(&pkg, Some(&home_a));
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    let published = publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    );
    assert!(
        published.is_ok(),
        "expected publish under home_a: {:?}",
        published.err()
    );

    // Identical dependency tree under a different HOME path produces an exact hit.
    let hit_b = try_serve_exact_hit(&ExactHitContext {
        input: pkg.to_str().unwrap(),
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: Some(&home_b),
        build_output: None,
        browser_output: None,
    });
    assert!(
        matches!(hit_b, ExactHitLookup::Hit(_)),
        "expected exact hit across identical home_b"
    );

    // Output collision against the resolved external library file under home_b is still caught.
    let lib_iface_b = home_b.join("extlib/src/badge.fab");
    let collision_b = try_serve_exact_hit(&ExactHitContext {
        input: pkg.to_str().unwrap(),
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: Some(&home_b),
        build_output: Some(&lib_iface_b),
        browser_output: None,
    });
    assert!(
        matches!(collision_b, ExactHitLookup::Collision(_)),
        "expected output collision check to resolve live home_b interface path"
    );

    // Modified dependency under home_c fails closed with a miss.
    let miss_c = try_serve_exact_hit(&ExactHitContext {
        input: pkg.to_str().unwrap(),
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: Some(&home_c),
        build_output: None,
        browser_output: None,
    });
    assert!(
        matches!(miss_c, ExactHitLookup::Miss { .. }),
        "expected miss when resolved dependency under home_c differs"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn driver_g5_gate_enforces_fail_closed_combined_eligibility() {
    use radix::program::ir_cache::{
        CombinedDecision, CombinedMissReason, ComptimeReevaluateReason, ComptimeReuseVerdict,
    };

    let clean = evaluate_driver_g5_gate(false, false, false, false, None, None, None, None);
    assert_eq!(
        clean,
        CombinedDecision::ConservativeMiss {
            reasons: vec![CombinedMissReason::NoPositiveReuseEvidence],
        }
    );
    assert!(is_gate_clear_for_core_v1(&clean));

    for blocked in [
        evaluate_driver_g5_gate(true, false, false, false, None, None, None, None),
        evaluate_driver_g5_gate(false, true, false, false, None, None, None, None),
        evaluate_driver_g5_gate(false, false, true, false, None, None, None, None),
        evaluate_driver_g5_gate(false, false, false, true, None, None, None, None),
    ] {
        assert!(!is_gate_clear_for_core_v1(&blocked));
        assert!(blocked.is_conservative_miss());
    }

    let reeval = ComptimeReuseVerdict::MustReevaluate {
        reasons: vec![ComptimeReevaluateReason::OwnSourceChanged],
    };
    let invalidated =
        evaluate_driver_g5_gate(false, false, false, false, Some(&reeval), None, None, None);
    assert!(invalidated.is_invalidate());
    assert!(!is_gate_clear_for_core_v1(&invalidated));

    let unchanged = ComptimeReuseVerdict::Unchanged;
    let admitted = evaluate_driver_g5_gate(
        false,
        false,
        false,
        false,
        Some(&unchanged),
        None,
        None,
        None,
    );
    assert!(matches!(admitted, CombinedDecision::Reuse { .. }));
    assert!(is_gate_clear_for_core_v1(&admitted));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn comptime_reads_fail_closed_gates_and_invalidation_plan() {
    use radix::program::ir_cache::{
        COMPTIME_READS_SCHEMA_VERSION, ComptimeEmbeddedInput, ComptimeReadManifest,
        ComptimeReadValidity, ComptimeUnknownReadReason, LogicalModuleId, MetadataPresence,
        SummaryConstValue,
    };

    #[cfg(feature = "mir-clif")]
    faber_cli::package::register_clif_runtime();

    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_comptime_chain_package(&pkg, "5", "helper.leaf() + 10", 7);
    let pkg_str = pkg.to_str().unwrap();

    // Cold capture and publish must persist Complete comptime_reads manifest on src/fold.fab.
    let caps = sample_caps(true, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let pre = snapshot_pre_prepare(pkg_str, PackageRouteKind::Emit, &caps, None);
    let mut capture = PreparedCacheCapture::empty_placeholder();
    let temp = super::super::emitter_package::prepare_with_options_and_cache(
        pkg_str,
        None,
        true,
        caps.host_float_widen,
        false,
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
    publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
    .expect("comptime chain publish should succeed");

    let store = GenerationStore::for_v2_route(
        cache_store_root(&pkg),
        radix::program::ir_cache::V2HeadRoute::wasm_emit(),
    );
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = load_validated_package_metadata(&pinned).unwrap();
    let fold_entry = meta
        .admission_record
        .manifest_metadata
        .modules
        .iter()
        .find(|m| m.source == "src/fold.fab")
        .expect("src/fold.fab entry persisted");
    let fold_manifest = fold_entry
        .comptime_reads
        .as_ref()
        .expect("src/fold.fab comptime_reads persisted");
    assert!(fold_manifest.is_complete());
    assert!(fold_manifest.is_evaluated_shadow);
    assert_eq!(
        fold_manifest.folded_exports.get("ANSWER"),
        Some(&MetadataPresence::Known(SummaryConstValue::Int(15)))
    );
    assert!(
        fold_manifest
            .body_reads
            .iter()
            .any(|r| r.provider.source_path == "src/helper.fab" && r.symbol == "leaf")
    );
    assert!(
        fold_manifest
            .body_reads
            .iter()
            .any(|r| r.provider.source_path == "src/provider.fab" && r.symbol == "compute")
    );

    // Exact-hit verification passes for complete manifest and fails closed for Incomplete or
    // modified embedded input.
    assert!(
        super::super::ir_cache_comptime::verify_persisted_comptime_reads_for_exact_hit(
            &pkg,
            &meta.admission_record.manifest_metadata.modules,
        )
        .is_ok()
    );

    let owner = meta.admission_record.exact_key.package.clone();
    let incomplete = ComptimeReadManifest::build(ComptimeReadManifest {
        schema_version: COMPTIME_READS_SCHEMA_VERSION,
        module: LogicalModuleId::new(owner.clone(), "src/fold.fab").unwrap(),
        is_evaluated_shadow: true,
        validity: ComptimeReadValidity::Incomplete {
            reasons: vec![ComptimeUnknownReadReason::DynamicOrUntrackedRead {
                module: "src/fold.fab".to_owned(),
                detail: "synthetic untracked read".to_owned(),
            }],
        },
        body_reads: std::collections::BTreeSet::new(),
        embedded_inputs: std::collections::BTreeSet::new(),
        folded_exports: std::collections::BTreeMap::new(),
        republished_summary_digest: None,
        manifest_digest: Sha256Hex::of_bytes(b""),
    })
    .unwrap();
    assert!(
        super::super::ir_cache_comptime::find_incomplete_comptime_read([&incomplete]).is_some()
    );
    let mut bad_modules = meta.admission_record.manifest_metadata.modules.clone();
    if let Some(m) = bad_modules.iter_mut().find(|m| m.source == "src/fold.fab") {
        m.comptime_reads = Some(incomplete);
    }
    assert!(
        super::super::ir_cache_comptime::verify_persisted_comptime_reads_for_exact_hit(
            &pkg,
            &bad_modules,
        )
        .is_err()
    );

    let mut embed_set = std::collections::BTreeSet::new();
    embed_set.insert(ComptimeEmbeddedInput {
        path: "data.txt".to_owned(),
        sha256: Sha256Hex::of_bytes(b"v1"),
    });
    let with_embed = ComptimeReadManifest::build(ComptimeReadManifest {
        schema_version: COMPTIME_READS_SCHEMA_VERSION,
        module: LogicalModuleId::new(owner, "src/fold.fab").unwrap(),
        is_evaluated_shadow: true,
        validity: ComptimeReadValidity::Complete,
        body_reads: std::collections::BTreeSet::new(),
        embedded_inputs: embed_set,
        folded_exports: std::collections::BTreeMap::new(),
        republished_summary_digest: None,
        manifest_digest: Sha256Hex::of_bytes(b""),
    })
    .unwrap();
    let mut embed_modules = meta.admission_record.manifest_metadata.modules.clone();
    if let Some(m) = embed_modules
        .iter_mut()
        .find(|m| m.source == "src/fold.fab")
    {
        m.comptime_reads = Some(with_embed);
    }
    assert!(
        super::super::ir_cache_comptime::verify_persisted_comptime_reads_for_exact_hit(
            &pkg,
            &embed_modules,
        )
        .is_err(),
        "missing embedded input must fail closed"
    );
    std::fs::write(pkg.join("data.txt"), b"v1").unwrap();
    assert!(
        super::super::ir_cache_comptime::verify_persisted_comptime_reads_for_exact_hit(
            &pkg,
            &embed_modules,
        )
        .is_ok()
    );
    std::fs::write(pkg.join("data.txt"), b"v2").unwrap();
    assert!(
        super::super::ir_cache_comptime::verify_persisted_comptime_reads_for_exact_hit(
            &pkg,
            &embed_modules,
        )
        .is_err(),
        "modified embedded input must fail closed"
    );
    drop(pinned);
}

#[cfg(feature = "hir-fhir")]
#[test]
fn template_deps_driver_persists_verifies_and_fails_closed_on_corruption() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"drv_tmpl\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[locale]\nlocale = \"la\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("provider.fab"),
        "+++\nlocale = \"la\"\n+++\n\n@ privata\nfunctio leaf_bias(signatus n) → signatus {\n    redde n + 1\n}\n\n@ publica\nfunctio apply_template<T>(T item, signatus n) → signatus {\n    redde leaf_bias(n) * 2\n}\n\n@ publica\nfunctio ordinary_add(signatus a, signatus b) → signatus {\n    redde a + b\n}\n",
    )
    .unwrap();
    std::fs::write(
        src.join("tc.fab"),
        "+++\nlocale = \"la\"\n+++\n\nimporta ex \"./provider\" sit prov\n@ publica\nfunctio run() → signatus {\n    redde prov.apply_template(1, 2)\n}\n",
    )
    .unwrap();
    std::fs::write(
        src.join("oc.fab"),
        "+++\nlocale = \"la\"\n+++\n\nimporta ex \"./provider\" sit prov\n@ publica\nfunctio run() → signatus {\n    redde prov.ordinary_add(3, 4)\n}\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"la\"\n+++\n\nimporta ex \"./tc\" sit tc\nimporta ex \"./oc\" sit oc\n@ publica\nfunctio main_val() → signatus {\n    redde tc.run() + oc.run()\n}\n",
    )
    .unwrap();

    let pkg_str = pkg.to_str().unwrap();
    let caps = sample_caps(true, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let pre = snapshot_pre_prepare(pkg_str, PackageRouteKind::Emit, &caps, None).expect("pre");
    let mut capture = PreparedCacheCapture::empty_placeholder();
    capture.policy_digest = pre.initial_policy.compute_digest().ok();
    let temp = super::super::emitter_package::prepare_with_options_and_cache(
        pkg_str,
        None,
        true,
        caps.host_float_widen,
        false,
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
    assert!(
        capture.template_deps.is_some(),
        "cold capture must attach PackageTemplateDeps"
    );
    let td_miss = capture
        .template_deps
        .as_ref()
        .and_then(|td| td.first_miss_reason())
        .map(ToString::to_string);
    assert!(
        capture.frontend_skip_library_facts.is_some(),
        "cold capture must attach frontend_skip_library_facts for template package (td_miss={td_miss:?}, warnings={})",
        capture.warning_count
    );
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
    .expect("publish with template deps");

    let ctx = ExactHitContext {
        input: pkg_str,
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    };
    assert!(matches!(try_serve_exact_hit(&ctx), ExactHitLookup::Hit(_)));

    let store = GenerationStore::for_v2_route(
        cache_store_root(&pkg),
        radix::program::ir_cache::V2HeadRoute::wasm_emit(),
    );
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = load_validated_package_metadata(&pinned).unwrap();
    let deps_digest = meta
        .admission_record
        .template_deps_digest
        .clone()
        .expect("template_deps_digest persisted");
    let loaded =
        radix::program::ir_cache::load_template_deps_record(&pinned, &meta.admission_record)
            .unwrap()
            .expect("template deps loaded");
    assert!(!loaded.has_conservative_miss());
    drop(pinned);

    // Corrupting the template deps blob forces exact hit and frontend skip to fail closed.
    let shard = &deps_digest.sha256.as_str()[..2];
    let blob_path = cache_store_root(&pkg)
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", deps_digest.sha256));
    std::fs::write(&blob_path, b"corrupt-template-deps").unwrap();
    assert!(matches!(
        try_serve_exact_hit(&ctx),
        ExactHitLookup::Miss { .. }
    ));
    assert!(matches!(
        try_analyze_with_frontend_skip(&ctx).unwrap(),
        FrontendSkipLookup::Fallback { .. }
    ));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn driver_g5_gate_composes_g1_g2_g3_g4_fail_closed() {
    use radix::program::ir_cache::{
        CombinedDecision, CombinedReuseClass, ComptimeReuseVerdict, DemandFallbackReason,
        DeviceDemandReuseVerdict, DiagnosticReplayEligibility, TemplateMissReason,
        TemplateReuseVerdict,
    };

    let g1_ok = ComptimeReuseVerdict::Unchanged;
    let g2_ok = TemplateReuseVerdict::Reusable;
    let g3_ok = DeviceDemandReuseVerdict::Incremental;
    let g4_ok = DiagnosticReplayEligibility::Eligible {
        record_digest: Sha256Hex::of_bytes(b"replay"),
        diagnostic_count: 1,
        warning_count: 1,
        error_count: 0,
        suppressed_count: 0,
    };

    let all_ok = evaluate_driver_g5_gate(
        false,
        true,
        false,
        false,
        Some(&g1_ok),
        Some(&g2_ok),
        Some(&g3_ok),
        Some(&g4_ok),
    );
    match &all_ok {
        CombinedDecision::Reuse {
            admitted_classes,
            warning_bearing_replay,
        } => {
            assert!(*warning_bearing_replay);
            assert!(admitted_classes.contains(&CombinedReuseClass::ComptimeReadClosure));
            assert!(admitted_classes.contains(&CombinedReuseClass::TemplateAndDefaults));
            assert!(admitted_classes.contains(&CombinedReuseClass::DeviceDemand));
            assert!(admitted_classes.contains(&CombinedReuseClass::DiagnosticReplay));
        }
        other => panic!("expected combined Reuse, got {other:?}"),
    }
    assert!(is_gate_clear_for_core_v1(&all_ok));

    let g2_miss = TemplateReuseVerdict::ConservativeMiss {
        reasons: vec![TemplateMissReason::InvalidRecord {
            detail: "corrupt".to_owned(),
        }],
    };
    let g2_blocked = evaluate_driver_g5_gate(
        false,
        true,
        false,
        false,
        Some(&g1_ok),
        Some(&g2_miss),
        Some(&g3_ok),
        Some(&g4_ok),
    );
    assert!(g2_blocked.is_conservative_miss());
    assert!(!is_gate_clear_for_core_v1(&g2_blocked));

    let g3_miss = DeviceDemandReuseVerdict::FullFallback {
        reasons: vec![DemandFallbackReason::PolicyChanged {
            field: "safe".to_owned(),
            baseline: "false".to_owned(),
            current: "true".to_owned(),
        }],
    };
    let g3_blocked = evaluate_driver_g5_gate(
        false,
        true,
        false,
        false,
        Some(&g1_ok),
        Some(&g2_ok),
        Some(&g3_miss),
        Some(&g4_ok),
    );
    assert!(g3_blocked.is_conservative_miss());
    assert!(!is_gate_clear_for_core_v1(&g3_blocked));

    let g4_missing = evaluate_driver_g5_gate(
        false,
        true,
        false,
        false,
        Some(&g1_ok),
        Some(&g2_ok),
        Some(&g3_ok),
        None,
    );
    assert!(g4_missing.is_conservative_miss());
    assert!(!is_gate_clear_for_core_v1(&g4_missing));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn device_demand_driver_persists_hits_and_fails_closed_on_policy_and_corruption() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"drv_dev\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("math.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn scale(f32 x) → f32 ∴ (x * x) / x\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./math\" let math\nmain {\n  let f32 x ← 2.0\n  let f32 ? ← math.scale(x)\n  do eligible {\n    let f32 ? ← math.scale(x)\n  }\n}\n",
    )
    .unwrap();

    let pkg_str = pkg.to_str().unwrap();
    let caps = sample_caps(true, false, false, radix_hir_fhir::SCHEMA_VERSION);
    let pre = snapshot_pre_prepare(pkg_str, PackageRouteKind::Emit, &caps, None).expect("pre");
    let mut capture = PreparedCacheCapture::empty_placeholder();
    capture.policy_digest = pre.initial_policy.compute_digest().ok();
    let temp = super::super::emitter_package::prepare_with_options_and_cache(
        pkg_str,
        None,
        true,
        caps.host_float_widen,
        false,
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
    let demand = capture
        .device_demand
        .as_ref()
        .expect("cold capture must attach DeviceDemandSnapshot for kernel package");
    assert!(demand.evidence_state.is_complete());
    assert!(demand.verify_digest());

    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
    .expect("publish with device demand");

    let ctx = ExactHitContext {
        input: pkg_str,
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    };
    assert!(matches!(try_serve_exact_hit(&ctx), ExactHitLookup::Hit(_)));

    // Device-bearing package stays off the non-device frontend-skip path.
    assert!(matches!(
        try_analyze_with_frontend_skip(&ctx).unwrap(),
        FrontendSkipLookup::Fallback { .. }
    ));

    // Flipping `deny_kernel_tiers` (`safe`) fails closed via G3 policy check.
    let mut safe_config = build_analysis_config(Path::new(pkg_str), None);
    safe_config.deny_kernel_tiers = true;
    assert!(matches!(
        try_serve_exact_hit_with_config(&ctx, &safe_config, None),
        ExactHitLookup::Miss { .. }
    ));

    let store = GenerationStore::for_v2_route(
        cache_store_root(&pkg),
        radix::program::ir_cache::V2HeadRoute::wasm_emit(),
    );
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = load_validated_package_metadata(&pinned).unwrap();
    let demand_digest = meta
        .admission_record
        .device_demand_digest
        .clone()
        .expect("device_demand_digest persisted");
    let loaded =
        radix::program::ir_cache::load_device_demand_record(&pinned, &meta.admission_record)
            .unwrap()
            .expect("device demand snapshot loaded");
    assert!(loaded.evidence_state.is_complete());
    drop(pinned);

    // Corrupting the device demand blob forces exact hit to fail closed.
    let shard = &demand_digest.sha256.as_str()[..2];
    let blob_path = cache_store_root(&pkg)
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", demand_digest.sha256));
    std::fs::write(&blob_path, b"corrupt-device-demand").unwrap();
    assert!(matches!(
        try_serve_exact_hit(&ctx),
        ExactHitLookup::Miss { .. }
    ));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn single_module_exact_miss_skips_frontend_skip_and_pre_encode_reuse() {
    let temp_dir = tempfile::tempdir().unwrap();
    let pkg = temp_dir.path().join("single_pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"single-pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "@ public\nfn compute(signed x) → signed {\n    return x + 1\n}\n",
    )
    .unwrap();

    let pkg_str = pkg.to_str().unwrap();
    let caps = sample_caps(true, true, false, radix_hir_fhir::SCHEMA_VERSION);
    let cold_session =
        TransportReuseSession::open(pkg_str, PackageRouteKind::Emit, &caps, None).expect("session");
    assert!(!cold_session.can_attempt_reuse_for_package(1));
    assert!(!cold_session.can_attempt_reuse_for_package(8));

    let pre = snapshot_pre_prepare(pkg_str, PackageRouteKind::Emit, &caps, None).expect("pre");
    let mut capture = PreparedCacheCapture::empty_placeholder();
    capture.policy_digest = pre.initial_policy.compute_digest().ok();
    let mut reuse_session =
        TransportReuseSession::open(pkg_str, PackageRouteKind::Emit, &caps, None).expect("session");
    let temp = super::super::emitter_package::prepare_with_options_and_preflight_and_cache(
        pkg_str,
        None,
        true,
        caps.host_float_widen,
        false,
        None,
        None,
        None,
        false,
        "wasm",
        caps.supports_rational,
        super::super::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
        super::super::emitter_package::PackageHirLayout::Compact,
        None,
        Some(&mut capture),
        Some(&mut reuse_session),
    )
    .unwrap();
    let single_pass_digest = capture.modules[0]
        .transport_reuse
        .as_ref()
        .and_then(radix::program::ir_cache::TransportReuseEvidence::verified_digest)
        .expect("single-pass digest populated")
        .as_str()
        .to_owned();
    finalize_initial_snapshot(&mut capture, Some(&pre), PackageRouteKind::Emit, &caps);
    publish_after_cold_prepare_checked(
        temp.path(),
        PackageRouteKind::Emit,
        &caps,
        &capture,
        CacheControlMode::Enabled,
    )
    .expect("publish single-file package");

    let warm_session =
        TransportReuseSession::open(pkg_str, PackageRouteKind::Emit, &caps, None).expect("session");
    assert!(!warm_session.can_attempt_reuse_for_package(1));
    assert!(warm_session.can_attempt_reuse_for_package(2));

    // Confirm single-pass digest matches the standalone `compute_module_evidence` digest verbatim.
    let config = build_analysis_config(Path::new(pkg_str), None);
    let pkg_analyzed = radix::program::analyze::analyze_package(
        &config,
        Path::new(pkg_str),
        &faber_cli::package::faber_analysis_seams(),
    )
    .expect("analyze single-file pkg");
    let (_id, node) = pkg_analyzed.nodes.iter().next().expect("sole module");
    let mut cmp_session =
        TransportReuseSession::open(pkg_str, PackageRouteKind::Emit, &caps, None).expect("session");
    let direct_ev = cmp_session
        .compute_module_evidence(
            "src/main.fab",
            &node.analysis,
            &BTreeSet::new(),
            BTreeMap::new(),
            Vec::new(),
        )
        .expect("direct evidence");
    assert_eq!(
        direct_ev.verified_digest().expect("direct digest").as_str(),
        single_pass_digest
    );

    // Edit the sole file and verify `try_analyze_with_frontend_skip_after_exact_miss`
    // short-circuits immediately with zero analyzed modules.
    std::fs::write(
        src.join("main.fab"),
        "@ public\nfn compute(signed x) → signed {\n    return x + 2\n}\n",
    )
    .unwrap();
    let ctx = ExactHitContext {
        input: pkg_str,
        target: "wasm",
        route: PackageRouteKind::Emit,
        package_mode: true,
        caps: &caps,
        library_home: None,
        build_output: None,
        browser_output: None,
    };
    let (res, report) = phase_counts::capture("emit", "wasm", || {
        try_analyze_with_frontend_skip_after_exact_miss(&ctx).unwrap()
    });
    assert!(matches!(
        res,
        FrontendSkipLookup::Fallback { ref reason }
            if reason == "single-module package cannot skip on exact miss"
    ));
    assert_eq!(report.preflight.modules_analyzed, 0);
    assert_eq!(report.preflight.analyses, 0);
}
