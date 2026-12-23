use std::fs::{self, File};

use faber_cli::{exit_status, package};
use radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES;

use super::imp::{
    HostLirRoute, capture_host_lir_key_context, emit_lir_with_host_cache,
    host_lir_abi_profile_for_target, refresh_portable_lir_cache_file, validate_lir_sexp_bytes,
    validate_lir_sexp_bytes_for_family,
};
use crate::commands::phase_counts;
use crate::commands::source::read_source_file_with_limit;

const LIR_FIXTURE: &str = concat!(
    "+++ toml\n",
    "locale = \"la\"\n",
    "\n",
    "+++ faber\n",
    "# multi-byte UTF-8 comment: →\n",
    "functio saluta() {}\n",
);

fn test_config() -> radix::module::driver::Config {
    package::product_locale_base().with_target(radix::module::codegen::Target::MirStepper)
}

#[test]
fn portable_lir_cache_respects_source_byte_limit() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Oversized input at the production 64 MiB limit is rejected before analysis without touching the file.
    let oversized_sparse = dir.path().join("oversized-sparse.fab");
    let sparse_len = MAX_PACKAGE_SOURCE_BYTES + 1;
    let file = File::create(&oversized_sparse).expect("create sparse file");
    file.set_len(sparse_len).expect("size sparse file");
    drop(file);

    let err = refresh_portable_lir_cache_file(&oversized_sparse, MAX_PACKAGE_SOURCE_BYTES, || {
        panic!("config must not be built for oversized input")
    })
    .expect_err("oversized sparse input must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    let combined = err.messages.join("\n");
    assert!(
        combined.contains(&MAX_PACKAGE_SOURCE_BYTES.to_string()),
        "diagnostic should name the byte limit: {combined}"
    );
    assert_eq!(
        fs::metadata(&oversized_sparse).expect("metadata").len(),
        sparse_len,
        "oversized sparse input must stay untouched"
    );

    // 2. Oversized input against a small injected limit fails without touching the file.
    let small_oversized = dir.path().join("small-oversized.fab");
    fs::write(&small_oversized, LIR_FIXTURE).expect("write fixture");
    let fixture_bytes = u64::try_from(LIR_FIXTURE.len()).expect("fixture len");
    let err = refresh_portable_lir_cache_file(&small_oversized, fixture_bytes - 1, || {
        panic!("config must not be built for oversized input")
    })
    .expect_err("input 1 byte over limit must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert_eq!(
        fs::read(&small_oversized).expect("read back"),
        LIR_FIXTURE.as_bytes(),
        "oversized input must remain unmodified"
    );

    // 3. Measure exact refreshed UTF-8 byte length on a probe file.
    let probe = dir.path().join("probe.fab");
    fs::write(&probe, LIR_FIXTURE).expect("write probe");
    refresh_portable_lir_cache_file(&probe, MAX_PACKAGE_SOURCE_BYTES, test_config)
        .expect("probe refresh succeeds");
    let probe_text = fs::read_to_string(&probe).expect("read probe");
    let refreshed_bytes = u64::try_from(probe_text.len()).expect("refreshed byte len");
    let refreshed_chars = u64::try_from(probe_text.chars().count()).expect("refreshed char len");
    assert!(
        refreshed_bytes > fixture_bytes,
        "spliced LIR cache must grow the source file"
    );
    assert!(
        refreshed_bytes > refreshed_chars + 1,
        "fixture must carry multi-byte UTF-8 so byte length exceeds char count"
    );

    // 4. Legal input whose splice crosses the limit by 1 UTF-8 byte fails without modifying the file.
    let boundary = dir.path().join("boundary.fab");
    fs::write(&boundary, LIR_FIXTURE).expect("write boundary");
    let err = refresh_portable_lir_cache_file(&boundary, refreshed_bytes - 1, test_config)
        .expect_err("splice 1 byte over limit must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    let combined = err.messages.join("\n");
    assert!(
        combined.contains(&refreshed_bytes.to_string())
            && combined.contains(&(refreshed_bytes - 1).to_string()),
        "diagnostic should report refreshed size and limit: {combined}"
    );
    assert_eq!(
        fs::read(&boundary).expect("read after splice refusal"),
        LIR_FIXTURE.as_bytes(),
        "refused splice must leave source intact"
    );

    // 5. Legal input at exact input equality whose splice crosses the limit fails without modifying the file.
    let err = refresh_portable_lir_cache_file(&boundary, fixture_bytes, test_config)
        .expect_err("exact-limit input whose splice grows must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert_eq!(
        fs::read(&boundary).expect("read after exact-input refusal"),
        LIR_FIXTURE.as_bytes(),
        "refused splice on exact-limit input must leave source intact"
    );

    // 6. Equality at the refreshed limit is allowed.
    refresh_portable_lir_cache_file(&boundary, refreshed_bytes, test_config)
        .expect("exact refreshed byte limit must succeed");
    let after_refresh = fs::read(&boundary).expect("read refreshed");
    assert_eq!(
        u64::try_from(after_refresh.len()).expect("written len"),
        refreshed_bytes
    );
    let after_refresh_str = String::from_utf8(after_refresh.clone()).expect("utf-8");
    let split = radix::module::driver::split_frontmatter(&after_refresh_str).expect("split");
    assert!(split.lir_section().is_some(), "stamped LIR section written");

    // 7. Fresh hit at exact limit stays byte-identical.
    refresh_portable_lir_cache_file(&boundary, refreshed_bytes, test_config)
        .expect("fresh hit at exact limit must succeed");
    assert_eq!(
        fs::read(&boundary).expect("read after fresh hit"),
        after_refresh,
        "fresh hit must leave file byte-identical"
    );

    // 8. Standalone emit can read back the refreshed file through the bounded source reader.
    let read_back = read_source_file_with_limit(&boundary, refreshed_bytes)
        .expect("bounded source reader must accept exact-limit refreshed file");
    let emitted = radix::services::emit_portable_lir_document(
        &boundary.display().to_string(),
        &read_back,
        test_config(),
    )
    .expect("standalone emit must succeed on refreshed file");
    assert!(
        emitted.text.starts_with("+++ sexp lir\n"),
        "{}",
        emitted.text
    );
    assert!(emitted.text.contains("(schema 1)"), "{}", emitted.text);
    assert!(emitted.text.contains("\"saluta\""), "{}", emitted.text);
}

#[test]
fn emit_lir_links_norma_console_print_and_format() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("console_probe.fab");
    fs::write(
        &src,
        concat!(
            "+++ toml\n",
            "locale = \"en\"\n\n",
            "+++ faber\n",
            "import from \"norma:console\"\n\n",
            "main {\n",
            "    console.out ⇇ \"hello\\n\"\n",
            "    console.out ⇇ \"val=§\\n\"(42)\n",
            "    console.print(\"hi\")\n",
            "}\n",
        ),
    )
    .expect("write probe");
    let mut config = test_config();
    config.norma_fallback_home = Some(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("native")
            .join("norma")
            .join("src"),
    );
    let document = package::with_interpreted_lowered_package_mir(&config, &src, |lowered| {
        radix::services::lower_validated_mir_to_lir_document(&lowered.validated)
    })
    .expect("package MIR")
    .expect("lower linked Norma console MIR to LIR");

    assert!(document.starts_with("+++ sexp lir\n"), "{document}");
    assert!(document.contains("(schema 1)"), "{document}");
    let decoded = radix_lir::sexp::decode(
        document
            .strip_prefix("+++ sexp lir\n")
            .expect("standalone header"),
    )
    .expect("decode linked LIR");
    assert!(
        radix::services::PortableLirProfile::clif_host().thread_arena,
        "canonical clif-host LIR profile must enable thread_arena"
    );
    assert!(
        !decoded.imports.is_empty()
            && decoded
                .imports
                .iter()
                .all(|imp| imp.sig.params.first() == Some(&radix_lir::Ty::Ptr)),
        "linked LIR imports must carry leading arena ptr"
    );
    for expected in [
        "\"print\"",
        "\"sink\"",
        "__faber_rt_v1_text_i64",
        "__faber_rt_v1_text_concat",
    ] {
        assert!(
            document.contains(expected),
            "expected `{expected}` in emitted LIR document"
        );
    }
}

#[test]
fn host_lir_cache_matches_clif_host_target_and_revalidates_against_fresh_emit() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use radix::program::ir_cache::{
        CacheControlMode, GenerationStore, HOST_LIR_CACHE_SCHEMA_VERSION, HostLirAbiProfile,
        HostLirCache, HostLirCacheKey, HostLirCacheKeyError, HostLirCacheKeyInputs, HostLirEndian,
        HostLirLookupOutcome, HostLirLoweringSettings, HostLirMissReason, HostLirWireFamily,
        LogicalModuleId, ManagedCache, PackageInstanceId, PayloadEncoding, Sha256Hex,
        StorageBudget, StoreFaultPolicy,
    };

    // Guard against drift between radix-program's default ABI profile and radix-lir's clif-host.
    let target = radix_lir::Target::clif_host();
    let abi = host_lir_abi_profile_for_target(&target);
    assert_eq!(abi, HostLirAbiProfile::clif_host());
    let expected_features: BTreeSet<String> = target
        .features
        .iter()
        .map(|f| f.name().to_owned())
        .collect();
    assert_eq!(abi.ptr_bytes, target.ptr_bytes);
    assert_eq!(abi.endian, HostLirEndian::Little);
    assert_eq!(abi.stack_align, target.stack_align);
    assert_eq!(abi.red_zone_bytes, target.red_zone_bytes);
    assert_eq!(abi.simd_bytes, target.simd_bytes);
    assert_eq!(abi.max_fast_returns, target.max_fast_returns);
    assert_eq!(abi.call_conv, radix_lir::CallConv::FaberFast.name());
    assert_eq!(abi.features, expected_features);

    // PortableLirProfile::clif_host() matches the exact same target & schema facts.
    let service_profile = radix::services::PortableLirProfile::clif_host();
    assert_eq!(
        service_profile.schema_version,
        radix_lir::sexp::SCHEMA_VERSION
    );
    assert_eq!(service_profile.target_id, target.id.0);
    assert_eq!(service_profile.ptr_bytes, abi.ptr_bytes);
    assert_eq!(service_profile.stack_align, abi.stack_align);
    assert_eq!(service_profile.red_zone_bytes, abi.red_zone_bytes);
    assert_eq!(service_profile.simd_bytes, abi.simd_bytes);
    assert_eq!(service_profile.max_fast_returns, abi.max_fast_returns);
    assert_eq!(service_profile.call_conv, abi.call_conv);
    assert_eq!(service_profile.layout_version, abi.layout_version);

    let dir = tempfile::tempdir().expect("tempdir");
    let cache = HostLirCache::new(ManagedCache::new(
        GenerationStore::new(dir.path()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    ));
    let pkg = PackageInstanceId::new("host-lir-probe", "0.1.0", "root").expect("pkg");
    let module = LogicalModuleId::new(pkg, "src/probe.fab").expect("module");
    let fresh =
        radix::services::emit_portable_lir_document("probe.fab", LIR_FIXTURE, test_config())
            .expect("fresh emit")
            .text;
    let base = HostLirCacheKeyInputs {
        cache_schema_version: HOST_LIR_CACHE_SCHEMA_VERSION,
        wire_family: HostLirWireFamily::Legacy,
        lir_schema_version: radix_lir::sexp::SCHEMA_VERSION,
        module,
        input_ir_digest: Sha256Hex::of_bytes(LIR_FIXTURE.as_bytes()),
        imported_interface_digests: BTreeMap::new(),
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        producer_build_identity: Some("test-build-id".to_owned()),
        edition: "balbus".to_owned(),
        target_id: target.id.0.clone(),
        abi,
        lowering: HostLirLoweringSettings::default(),
        package_transport: false,
    };

    // Package LIR transport derives a distinct key separated from single-file host LIR.
    let mut pkg_lir = base.clone();
    pkg_lir.package_transport = true;
    let base_key = HostLirCacheKey::derive(&base).expect("base host LIR key");
    let pkg_key = HostLirCacheKey::derive(&pkg_lir).expect("package LIR key");
    assert_ne!(pkg_key.digest(), base_key.digest());
    assert_ne!(pkg_key.derivation_key(), base_key.derivation_key());

    let emit_count = AtomicUsize::new(0);
    let compute = || {
        emit_count.fetch_add(1, Ordering::Relaxed);
        radix::services::emit_portable_lir_document("probe.fab", LIR_FIXTURE, test_config())
            .map(|o| o.text.into_bytes())
            .map_err(|errs| errs.join("\n"))
    };

    // First call computes; second call hits and matches fresh emit byte-for-byte.
    let first = cache
        .lookup_or_compute(
            &base,
            PayloadEncoding::Text,
            validate_lir_sexp_bytes,
            compute,
        )
        .expect("first compute");
    assert!(!first.is_hit());
    assert_eq!(first.bytes(), fresh.as_bytes());
    assert_eq!(emit_count.load(Ordering::Relaxed), 1);

    let hit = cache
        .lookup_or_compute(
            &base,
            PayloadEncoding::Text,
            validate_lir_sexp_bytes,
            compute,
        )
        .expect("repeated hit");
    assert!(hit.is_hit());
    assert_eq!(hit.bytes(), fresh.as_bytes());
    assert_eq!(emit_count.load(Ordering::Relaxed), 1);

    // Independent misses: input, ABI, target, schema.
    let mut changed_input = base.clone();
    changed_input.input_ir_digest = Sha256Hex::of_bytes(b"changed-input-ir");
    assert!(matches!(
        cache
            .lookup(&changed_input, validate_lir_sexp_bytes)
            .expect("input miss"),
        HostLirLookupOutcome::Miss(HostLirMissReason::KeyMismatch { .. })
    ));

    let mut changed_abi = base.clone();
    changed_abi.abi.red_zone_bytes = 128;
    assert_eq!(
        cache
            .lookup(&changed_abi, validate_lir_sexp_bytes)
            .expect("abi miss"),
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );

    let mut changed_target = base.clone();
    changed_target.target_id = "aarch64-apple-darwin".to_owned();
    assert_eq!(
        cache
            .lookup(&changed_target, validate_lir_sexp_bytes)
            .expect("target miss"),
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );

    let mut changed_schema = base.clone();
    changed_schema.lir_schema_version = radix_lir::sexp::SCHEMA_VERSION + 1;
    assert_eq!(
        cache
            .lookup(&changed_schema, validate_lir_sexp_bytes)
            .expect("schema miss"),
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );

    // Zero aliasing: canonical `(format 1)` and legacy `(schema 1)` both have version == 1
    // but derive distinct cache keys and never reuse each other's cached blobs.
    let mut canonical_inputs = base.clone();
    canonical_inputs.wire_family = HostLirWireFamily::Canonical;
    canonical_inputs.lir_schema_version = u64::from(radix_lir::sexp::CANONICAL_FORMAT_VERSION);
    assert_eq!(canonical_inputs.lir_schema_version, base.lir_schema_version);
    let canon_key = HostLirCacheKey::derive(&canonical_inputs).expect("canonical host LIR key");
    assert_ne!(canon_key.digest(), base_key.digest());
    assert_ne!(canon_key.profile_digest(), base_key.profile_digest());
    assert_ne!(canon_key.derivation_key(), base_key.derivation_key());
    assert_eq!(
        cache
            .lookup(&canonical_inputs, |bytes| {
                validate_lir_sexp_bytes_for_family(bytes, HostLirWireFamily::Canonical)
            })
            .expect("canonical lookup must miss legacy entry"),
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );
    let fresh_canon = radix::services::emit_portable_lir_document_with_format(
        "probe.fab",
        LIR_FIXTURE,
        test_config(),
        true,
    )
    .expect("fresh canonical emit")
    .text;
    assert!(fresh_canon.contains("(format 1)"));
    assert!(!fresh_canon.contains("(schema 1)"));
    assert!(
        validate_lir_sexp_bytes_for_family(fresh_canon.as_bytes(), HostLirWireFamily::Legacy)
            .is_err(),
        "legacy validator must reject canonical payload"
    );
    assert!(
        validate_lir_sexp_bytes_for_family(fresh.as_bytes(), HostLirWireFamily::Canonical).is_err(),
        "canonical validator must reject legacy payload"
    );
    let canon_stored = cache
        .lookup_or_compute(
            &canonical_inputs,
            PayloadEncoding::Text,
            |bytes| validate_lir_sexp_bytes_for_family(bytes, HostLirWireFamily::Canonical),
            || Ok(fresh_canon.clone().into_bytes()),
        )
        .expect("store canonical");
    assert!(!canon_stored.is_hit());
    let canon_hit = cache
        .lookup_or_compute(
            &canonical_inputs,
            PayloadEncoding::Text,
            |bytes| validate_lir_sexp_bytes_for_family(bytes, HostLirWireFamily::Canonical),
            || Err("must hit canonical cache".to_owned()),
        )
        .expect("canonical hit");
    assert!(canon_hit.is_hit());
    assert_eq!(canon_hit.bytes(), fresh_canon.as_bytes());
    let legacy_still_hit = cache
        .lookup_or_compute(
            &base,
            PayloadEncoding::Text,
            |bytes| validate_lir_sexp_bytes_for_family(bytes, HostLirWireFamily::Legacy),
            || Err("must hit legacy cache".to_owned()),
        )
        .expect("legacy still hits");
    assert!(legacy_still_hit.is_hit());
    assert_eq!(legacy_still_hit.bytes(), fresh.as_bytes());

    // Corrupt/invalid payloads (truncated, legacy target, schema mismatch, bad alignment) are
    // rejected before use with clean recompute matching fresh emit.
    let bad_align_program = radix_lir::Program {
        name: "bad_align".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![radix_lir::Function {
            id: radix_lir::FuncId(0),
            name: "bad_align".to_owned(),
            sig: radix_lir::Sig {
                params: vec![radix_lir::Ty::Ptr],
                rets: vec![radix_lir::Ty::I32],
                cc: radix_lir::CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![radix_lir::Block {
                id: radix_lir::BlockId(0),
                hint: radix_lir::BlockHint::Normal,
                params: vec![(radix_lir::ValId(0), radix_lir::Ty::Ptr)],
                insts: vec![radix_lir::Inst {
                    results: vec![(radix_lir::ValId(1), radix_lir::Ty::I32)],
                    op: radix_lir::Op::Load {
                        addr: radix_lir::ValId(0),
                        offset: 0,
                        ty: radix_lir::Ty::I32,
                        flags: radix_lir::MemFlags {
                            align: radix_lir::AlignFact::Bytes(3),
                            volatile: false,
                        },
                    },
                }],
                term: radix_lir::Term::Return {
                    vals: vec![radix_lir::ValId(1)],
                },
            }],
        }],
    };
    let bad_align_doc = radix_lir::sexp::format_section(&bad_align_program);
    let truncated_doc = &fresh[..fresh.len() / 2];
    let legacy_doc = fresh.replacen("(schema 1)", "(schema 1) (target \"clif-host\")", 1);
    let wrong_schema_doc = fresh.replacen("(schema 1)", "(schema 2)", 1);

    for (label, bad_bytes) in [
        ("truncated", truncated_doc.as_bytes()),
        ("legacy_target", legacy_doc.as_bytes()),
        ("schema_mismatch", wrong_schema_doc.as_bytes()),
        ("invalid_align", bad_align_doc.as_bytes()),
    ] {
        // Real validator rejects the bad payload directly, matching fresh emit rejection.
        assert!(
            validate_lir_sexp_bytes(bad_bytes).is_err(),
            "{label} payload must fail real LIR validation"
        );
        // Even if stored with a matching key and intact SHA-256 blob, lookup rejects it before use.
        cache
            .publish(&base, bad_bytes, PayloadEncoding::Text, |_| Ok(()))
            .expect("seed bad bytes");
        let miss = cache
            .lookup(&base, validate_lir_sexp_bytes)
            .expect("lookup bad bytes");
        assert!(
            matches!(
                miss,
                HostLirLookupOutcome::Miss(HostLirMissReason::InvalidPayload { .. })
            ),
            "{label} must fail closed as InvalidPayload, got {miss:?}"
        );
        // Recompute cleanly recovers the exact fresh emit bytes.
        let recovered = cache
            .lookup_or_compute(
                &base,
                PayloadEncoding::Text,
                validate_lir_sexp_bytes,
                compute,
            )
            .expect("recover cleanly");
        assert!(!recovered.is_hit(), "{label} must recompute");
        assert_eq!(
            recovered.bytes(),
            fresh.as_bytes(),
            "{label} must match fresh emit"
        );
    }

    // Stamped dual document reuse hits on fresh cache and falls back cleanly on truncated section.
    let split = radix::module::driver::split_frontmatter(LIR_FIXTURE).expect("split");
    let stamp = radix::services::portable_lir_freshness_stamp(split.body, &[]);
    let body_payload = fresh.strip_prefix("+++ sexp lir\n").expect("strip header");
    let stamped_fresh =
        radix::module::driver::splice_lir_section(LIR_FIXTURE, Some(&stamp), body_payload)
            .expect("splice fresh");
    let _ = radix::services::take_lir_section_cache_hits();
    let reused =
        radix::services::emit_portable_lir_document("probe.fab", &stamped_fresh, test_config())
            .expect("emit from stamped fresh");
    assert_eq!(radix::services::take_lir_section_cache_hits(), 1);
    assert_eq!(reused.text, fresh);

    let stamped_truncated = radix::module::driver::splice_lir_section(
        LIR_FIXTURE,
        Some(&stamp),
        &body_payload[..body_payload.len() / 2],
    )
    .expect("splice truncated");
    let _ = radix::services::take_lir_section_cache_hits();
    let fallback =
        radix::services::emit_portable_lir_document("probe.fab", &stamped_truncated, test_config())
            .expect("emit fallback from truncated");
    assert_eq!(radix::services::take_lir_section_cache_hits(), 0);
    assert_eq!(fallback.text, fresh);
}

#[test]
fn host_lir_cache_route_hits_emits_byte_identical_and_respects_opt_out_and_bypass() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use radix::program::ir_cache::{CacheControlMode, STORE_V2_RELATIVE_ROOT};

    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("probe.fab");
    fs::write(&src, LIR_FIXTURE).expect("write fixture");
    let store_root = dir.path().join(STORE_V2_RELATIVE_ROOT);
    let config = test_config();
    let target = radix_lir::Target::clif_host();
    let build_id = Some("git:test-612".to_owned());

    let fresh =
        radix::services::emit_portable_lir_document("probe.fab", LIR_FIXTURE, config.clone())
            .expect("fresh emit")
            .text;

    let calls = AtomicUsize::new(0);
    let compute = || {
        calls.fetch_add(1, Ordering::Relaxed);
        radix::services::emit_portable_lir_document("probe.fab", LIR_FIXTURE, config.clone())
            .map(|o| o.text)
    };

    // Default (None): untouched cold path, no store created.
    let out_none = emit_lir_with_host_cache(
        None,
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
        None,
        compute,
    )
    .expect("default emit");
    assert_eq!(out_none, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(!store_root.exists());

    // Bypass: no store created, always recomputes.
    let (out_bypass, bypass_report) = phase_counts::capture("emit", "lir", || {
        emit_lir_with_host_cache(
            Some(CacheControlMode::Bypass),
            &src,
            &config,
            HostLirRoute::Linked,
            &target,
            None,
            build_id.clone(),
            None,
            compute,
        )
        .expect("bypass emit")
    });
    assert_eq!(out_bypass, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(bypass_report.ir_cache.exact_hits, 0);
    assert_eq!(bypass_report.ir_cache.exact_misses, 1);
    assert!(!store_root.exists());

    // Enabled: first call misses and populates store; second call hits byte-identically.
    let (out_first, first_report) = phase_counts::capture("emit", "lir", || {
        emit_lir_with_host_cache(
            Some(CacheControlMode::Enabled),
            &src,
            &config,
            HostLirRoute::Linked,
            &target,
            None,
            build_id.clone(),
            None,
            compute,
        )
        .expect("first cached emit")
    });
    assert_eq!(out_first, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 3);
    assert_eq!(first_report.ir_cache.exact_hits, 0);
    assert_eq!(first_report.ir_cache.exact_misses, 1);
    assert!(store_root.is_dir());

    let (out_hit, hit_report) = phase_counts::capture("emit", "lir", || {
        emit_lir_with_host_cache(
            Some(CacheControlMode::Enabled),
            &src,
            &config,
            HostLirRoute::Linked,
            &target,
            None,
            build_id.clone(),
            None,
            compute,
        )
        .expect("second cached emit")
    });
    assert_eq!(out_hit, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 3, "hit must skip compute");
    assert_eq!(hit_report.ir_cache.exact_hits, 1);

    // Distinct route (Portable vs Linked) does not alias the Linked cache entry.
    let out_portable = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Portable,
        &target,
        None,
        build_id,
        None,
        compute,
    )
    .expect("portable route emit");
    assert_eq!(out_portable, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 4);
}

#[test]
fn host_lir_cache_route_invalidates_on_source_manifest_target_abi_and_policy_changes() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use radix::program::ir_cache::CacheControlMode;

    let build_id = Some("git:test-612".to_owned());
    let base_config = test_config();
    let base_target = radix_lir::Target::clif_host();

    // 1. Manifest-backed multi-file package: sibling edit and manifest edit invalidate cleanly.
    let pkg_dir = tempfile::tempdir().expect("pkg tempdir");
    let src_dir = pkg_dir.path().join("src");
    fs::create_dir_all(&src_dir).expect("create src");
    let manifest_path = pkg_dir.path().join("faber.toml");
    let main_path = src_dir.join("main.fab");
    let helper_path = src_dir.join("helper.fab");
    fs::write(
        &manifest_path,
        "[package]\nname = \"lir-pkg\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        &main_path,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nimporta ex \"./helper\"\nfunctio saluta() {}\n",
    )
    .expect("write main");
    fs::write(
        &helper_path,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\n@ public\nfunctio auxilium() → signatus { redde 1 }\n",
    )
    .expect("write helper");

    let (_, key_inputs) = capture_host_lir_key_context(
        &main_path,
        &base_config,
        HostLirRoute::Linked,
        &base_target,
        None,
        build_id.clone(),
    )
    .expect("manifest-backed package should be cache-eligible");
    assert!(
        key_inputs.lowering.thread_arena,
        "HostLirCache Linked route must use canonical thread_arena: true"
    );
    let (_, portable_key_inputs) = capture_host_lir_key_context(
        &main_path,
        &base_config,
        HostLirRoute::Portable,
        &base_target,
        None,
        build_id.clone(),
    )
    .expect("portable route key context");
    assert_eq!(
        portable_key_inputs.lowering.thread_arena, key_inputs.lowering.thread_arena,
        "Linked and Portable routes must share canonical thread_arena"
    );
    assert!(
        key_inputs.package_transport,
        "manifest-backed linked package LIR must set package_transport = true"
    );
    assert!(
        !portable_key_inputs.package_transport,
        "portable stamped LIR must keep package_transport = false"
    );

    let pkg_calls = AtomicUsize::new(0);
    let pkg_compute = || {
        let n = pkg_calls.fetch_add(1, Ordering::Relaxed);
        radix::services::emit_portable_lir_document(
            "main.fab",
            &format!("+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio f{n}() {{}}\n"),
            base_config.clone(),
        )
        .map(|o| o.text)
    };

    let first = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &main_path,
        &base_config,
        HostLirRoute::Linked,
        &base_target,
        None,
        build_id.clone(),
        None,
        pkg_compute,
    )
    .expect("pkg first");
    let hit = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &main_path,
        &base_config,
        HostLirRoute::Linked,
        &base_target,
        None,
        build_id.clone(),
        None,
        pkg_compute,
    )
    .expect("pkg hit");
    assert_eq!(hit, first);
    assert_eq!(pkg_calls.load(Ordering::Relaxed), 1);

    // Edit sibling helper -> must invalidate and recompute.
    fs::write(
        &helper_path,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\n@ public\nfunctio auxilium() → signatus { redde 2 }\n",
    )
    .expect("edit helper");
    let _after_helper = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &main_path,
        &base_config,
        HostLirRoute::Linked,
        &base_target,
        None,
        build_id.clone(),
        None,
        pkg_compute,
    )
    .expect("pkg after helper edit");
    assert_eq!(pkg_calls.load(Ordering::Relaxed), 2);

    // Edit manifest -> must invalidate and recompute.
    fs::write(
        &manifest_path,
        "[package]\nname = \"lir-pkg\"\nversion = \"0.2.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("edit manifest");
    let _after_manifest = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &main_path,
        &base_config,
        HostLirRoute::Linked,
        &base_target,
        None,
        build_id.clone(),
        None,
        pkg_compute,
    )
    .expect("pkg after manifest edit");
    assert_eq!(pkg_calls.load(Ordering::Relaxed), 3);

    // 2. Standalone file with local sibling import fails closed (never serves stale hit).
    let standalone_dir = tempfile::tempdir().expect("standalone tempdir");
    let standalone_main = standalone_dir.path().join("entry.fab");
    let standalone_helper = standalone_dir.path().join("sibling.fab");
    fs::write(
        &standalone_main,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nimporta ex \"./sibling\"\nfunctio main() {}\n",
    )
    .expect("write standalone main");
    fs::write(
        &standalone_helper,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio helper() {}\n",
    )
    .expect("write standalone helper");
    assert!(
        capture_host_lir_key_context(
            &standalone_main,
            &base_config,
            HostLirRoute::Linked,
            &base_target,
            None,
            build_id.clone(),
        )
        .is_none(),
        "standalone file with local relative import must fail closed to cold path"
    );

    // 3. Standalone file without local imports: source, target, ABI, and config changes invalidate.
    let single_dir = tempfile::tempdir().expect("single tempdir");
    let single_src = single_dir.path().join("single.fab");
    fs::write(&single_src, LIR_FIXTURE).expect("write single");
    let base_key = capture_host_lir_key_context(
        &single_src,
        &base_config,
        HostLirRoute::Linked,
        &base_target,
        None,
        build_id.clone(),
    )
    .expect("single key")
    .1;

    // Target id change.
    let mut alt_target = base_target.clone();
    alt_target.id = radix_lir::TargetId("aarch64-apple-darwin".to_owned());
    let alt_target_key = capture_host_lir_key_context(
        &single_src,
        &base_config,
        HostLirRoute::Linked,
        &alt_target,
        None,
        build_id.clone(),
    )
    .expect("alt target key")
    .1;
    assert_ne!(alt_target_key, base_key);

    // ABI red-zone change.
    let mut alt_abi = base_target.clone();
    alt_abi.red_zone_bytes = 128;
    let alt_abi_key = capture_host_lir_key_context(
        &single_src,
        &base_config,
        HostLirRoute::Linked,
        &alt_abi,
        None,
        build_id.clone(),
    )
    .expect("alt abi key")
    .1;
    assert_ne!(alt_abi_key, base_key);

    // Config flag changes.
    let mut deny_kernel = base_config.clone();
    deny_kernel.deny_kernel_tiers = true;
    assert_ne!(
        capture_host_lir_key_context(
            &single_src,
            &deny_kernel,
            HostLirRoute::Linked,
            &base_target,
            None,
            build_id.clone(),
        )
        .expect("deny_kernel key")
        .1,
        base_key
    );

    let mut det_kernel = base_config.clone();
    det_kernel.deterministic_kernels = true;
    assert_ne!(
        capture_host_lir_key_context(
            &single_src,
            &det_kernel,
            HostLirRoute::Linked,
            &base_target,
            None,
            build_id.clone(),
        )
        .expect("det_kernel key")
        .1,
        base_key
    );

    let mut providers_none = base_config.clone();
    providers_none.providers_none = true;
    assert_ne!(
        capture_host_lir_key_context(
            &single_src,
            &providers_none,
            HostLirRoute::Linked,
            &base_target,
            None,
            build_id.clone(),
        )
        .expect("providers_none key")
        .1,
        base_key
    );

    let mut eligible_mode = base_config.clone();
    eligible_mode.device_mode = radix::module::driver::DeviceMode::Eligible;
    assert_ne!(
        capture_host_lir_key_context(
            &single_src,
            &eligible_mode,
            HostLirRoute::Linked,
            &base_target,
            None,
            build_id.clone(),
        )
        .expect("eligible_mode key")
        .1,
        base_key
    );

    let mut deny_warnings = base_config.clone();
    deny_warnings.diagnostic_policy = radix::module::driver::DiagnosticPolicy::deny_warnings();
    assert_ne!(
        capture_host_lir_key_context(
            &single_src,
            &deny_warnings,
            HostLirRoute::Linked,
            &base_target,
            None,
            build_id.clone(),
        )
        .expect("deny_warnings key")
        .1,
        base_key
    );

    assert_ne!(
        capture_host_lir_key_context(
            &single_src,
            &base_config,
            HostLirRoute::Linked,
            &base_target,
            Some("en"),
            build_id.clone(),
        )
        .expect("explicit_locale key")
        .1,
        base_key
    );

    // Direct source edit invalidates.
    fs::write(
        &single_src,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio ave() {}\n",
    )
    .expect("edit single");
    assert_ne!(
        capture_host_lir_key_context(
            &single_src,
            &base_config,
            HostLirRoute::Linked,
            &base_target,
            None,
            build_id,
        )
        .expect("edited single key")
        .1,
        base_key
    );
}

#[test]
fn host_lir_cache_route_recovers_from_corrupt_blobs_and_unknown_build_identity() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use radix::program::ir_cache::{
        BLOBS_DIR_NAME, CacheControlMode, GenerationStore, HostLirCache, ManagedCache,
        PayloadEncoding, StorageBudget, StoreFaultPolicy,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("recover.fab");
    fs::write(&src, LIR_FIXTURE).expect("write fixture");
    let config = test_config();
    let target = radix_lir::Target::clif_host();
    let build_id = Some("git:test-612".to_owned());

    let fresh =
        radix::services::emit_portable_lir_document("recover.fab", LIR_FIXTURE, config.clone())
            .expect("fresh emit")
            .text;

    // Unknown or missing build identity fails open without creating a cache store.
    for unknown in [None, Some(String::new()), Some("unknown".to_owned())] {
        let store_dir = dir.path().join("unknown-store");
        let calls = AtomicUsize::new(0);
        let out = emit_lir_with_host_cache(
            Some(CacheControlMode::Enabled),
            &src,
            &config,
            HostLirRoute::Linked,
            &target,
            None,
            unknown,
            Some(&store_dir),
            || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(fresh.clone())
            },
        )
        .expect("unknown build id fails open");
        assert_eq!(out, fresh);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!store_dir.exists());
    }

    // Seed valid entry.
    let (store_root, key_inputs) = capture_host_lir_key_context(
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
    )
    .expect("key inputs");
    let calls = AtomicUsize::new(0);
    let compute = || {
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(fresh.clone())
    };
    let seeded = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
        None,
        compute,
    )
    .expect("seed");
    assert_eq!(seeded, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // 1. Corrupt every blob file on disk by truncating it (Gate 2 integrity check).
    let blobs_dir = store_root.join(BLOBS_DIR_NAME);
    let mut blob_count = 0usize;
    for entry in walk_files(&blobs_dir) {
        let bytes = fs::read(&entry).expect("read blob");
        fs::write(&entry, &bytes[..bytes.len() / 2]).expect("truncate blob");
        blob_count += 1;
    }
    assert!(blob_count >= 1, "expected at least one blob file");

    let recovered = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
        None,
        compute,
    )
    .expect("recover from truncated blob");
    assert_eq!(recovered, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    // Subsequent run hits again.
    let hit_after_recover = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
        None,
        compute,
    )
    .expect("hit after blob recovery");
    assert_eq!(hit_after_recover, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    // 2. Store a wrong-schema payload with intact SHA-256 (Gate 3 validator rejection).
    let wrong_schema = fresh.replacen("(schema 1)", "(schema 2)", 1);
    let cache = HostLirCache::new(ManagedCache::new(
        GenerationStore::for_v2_route(&store_root, radix::program::ir_cache::V2HeadRoute::lir()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    ));
    cache
        .publish(
            &key_inputs,
            wrong_schema.as_bytes(),
            PayloadEncoding::Text,
            |_| Ok(()),
        )
        .expect("seed wrong schema payload");
    let recovered_schema = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
        None,
        compute,
    )
    .expect("recover from wrong schema payload");
    assert_eq!(recovered_schema, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 3);

    let hit_after_schema = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
        None,
        compute,
    )
    .expect("hit after schema recovery");
    assert_eq!(hit_after_schema, fresh);
    assert_eq!(calls.load(Ordering::Relaxed), 3);

    // 3. Mid-build source drift returns fresh output without poisoning the store.
    let drift_store = dir.path().join("drift-store");
    let drift_src = dir.path().join("drift.fab");
    fs::write(&drift_src, LIR_FIXTURE).expect("write drift src");
    let edited = "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio mutata() {}\n";
    let drift_out = emit_lir_with_host_cache(
        Some(CacheControlMode::Enabled),
        &drift_src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id,
        Some(&drift_store),
        || {
            fs::write(&drift_src, edited).expect("mutate mid-build");
            Ok(fresh.clone())
        },
    )
    .expect("drift returns fresh output");
    assert_eq!(drift_out, fresh);
    assert!(
        !drift_store.exists(),
        "drifted build must not publish stale entry"
    );
}

#[test]
fn host_lir_cache_replaces_legacy_target_field_once_and_reuses_clean_entry() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use radix::program::ir_cache::{
        CacheControlMode, GenerationStore, HostLirCache, HostLirLookupOutcome, HostLirMissReason,
        ManagedCache, PayloadEncoding, StorageBudget, StoreFaultPolicy,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("legacy.fab");
    fs::write(&src, LIR_FIXTURE).expect("write fixture");
    let config = test_config();
    let target = radix_lir::Target::clif_host();
    let build_id = Some("git:test-768".to_owned());

    let fresh =
        radix::services::emit_portable_lir_document("legacy.fab", LIR_FIXTURE, config.clone())
            .expect("fresh emit")
            .text;
    let legacy_doc = fresh.replacen("(schema 1)", "(schema 1) (target \"clif-host\")", 1);
    assert_ne!(legacy_doc, fresh, "fixture must contain (schema 1)");

    let legacy_payload = legacy_doc
        .strip_prefix("+++ sexp lir\n")
        .expect("standalone header");
    assert_eq!(
        radix_lir::sexp::decode(legacy_payload),
        Err(radix_lir::sexp::CodecError::LegacyTargetField),
        "decoder must refuse legacy (target ...) envelope"
    );
    let stripped = legacy_payload.replacen(" (target \"clif-host\")", "", 1);
    radix_lir::validate(
        &radix_lir::sexp::decode(&stripped).expect("payload without legacy target decodes"),
    )
    .expect("payload without legacy target validates");

    let expected_err = radix_lir::sexp::CodecError::LegacyTargetField.to_string();
    assert_eq!(
        validate_lir_sexp_bytes(legacy_doc.as_bytes()),
        Err(expected_err.clone()),
        "validator must reject legacy (target ...) payload with LegacyTargetField"
    );

    let (store_root, key_inputs) = capture_host_lir_key_context(
        &src,
        &config,
        HostLirRoute::Linked,
        &target,
        None,
        build_id.clone(),
    )
    .expect("key inputs");
    let cache = HostLirCache::new(ManagedCache::new(
        GenerationStore::for_v2_route(&store_root, radix::program::ir_cache::V2HeadRoute::lir()),
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    ));
    cache
        .publish(
            &key_inputs,
            legacy_doc.as_bytes(),
            PayloadEncoding::Text,
            |_| Ok(()),
        )
        .expect("seed legacy target payload");

    let lookup = cache
        .lookup(&key_inputs, validate_lir_sexp_bytes)
        .expect("lookup legacy target payload");
    assert!(
        matches!(
            lookup,
            HostLirLookupOutcome::Miss(HostLirMissReason::InvalidPayload { ref detail })
                if detail == &expected_err
        ),
        "legacy target payload must miss as InvalidPayload(LegacyTargetField), got {lookup:?}"
    );

    let calls = AtomicUsize::new(0);
    let compute = || {
        calls.fetch_add(1, Ordering::Relaxed);
        radix::services::emit_portable_lir_document("legacy.fab", LIR_FIXTURE, config.clone())
            .map(|o| o.text)
    };

    // First call refuses the legacy payload (0 cache hits), recomputes, and replaces it once.
    let (first, first_report) = phase_counts::capture("emit", "lir", || {
        emit_lir_with_host_cache(
            Some(CacheControlMode::Enabled),
            &src,
            &config,
            HostLirRoute::Linked,
            &target,
            None,
            build_id.clone(),
            None,
            compute,
        )
        .expect("recover from legacy target payload")
    });
    assert_eq!(first, fresh);
    assert!(!first.contains("(target"), "{first}");
    assert_eq!(validate_lir_sexp_bytes(first.as_bytes()), Ok(()));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(first_report.ir_cache.exact_hits, 0);
    assert_eq!(first_report.ir_cache.exact_misses, 1);

    // Stored entry is now clean target-free schema-1 LIR.
    let stored = cache
        .lookup(&key_inputs, validate_lir_sexp_bytes)
        .expect("lookup replaced entry");
    assert!(
        matches!(stored, HostLirLookupOutcome::Hit(artifact) if artifact.bytes == fresh.as_bytes()),
        "replaced cache entry must be clean target-free LIR"
    );

    // Subsequent invocation hits cache cleanly without recomputing.
    let (second, second_report) = phase_counts::capture("emit", "lir", || {
        emit_lir_with_host_cache(
            Some(CacheControlMode::Enabled),
            &src,
            &config,
            HostLirRoute::Linked,
            &target,
            None,
            build_id,
            None,
            compute,
        )
        .expect("hit after legacy replacement")
    });
    assert_eq!(second, fresh);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "second call must hit cache"
    );
    assert_eq!(second_report.ir_cache.exact_hits, 1);
    assert_eq!(second_report.ir_cache.exact_misses, 0);
}

fn walk_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return files;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files.extend(walk_files(&path));
        } else if path.is_file() {
            files.push(path);
        }
    }
    files
}

fn lir_test_config_with_norma() -> radix::module::driver::Config {
    let mut config = package::product_locale_base().with_target(super::imp::default_lir_target());
    config.norma_fallback_home = Some(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("native")
            .join("norma")
            .join("src"),
    );
    config
}

#[test]
fn emit_linked_lir_retains_warnings_and_renders_locale_pack_prose() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("unit_step.fab");
    fs::write(
        &src,
        concat!(
            "+++ toml\n",
            "locale = \"en\"\n\n",
            "+++ faber\n",
            "fn sum_from(signed i, signed end) → signed {\n",
            "    mut signed total ← 0\n",
            "    mut signed j ← i\n",
            "    for ∞ while j ≺ end {\n",
            "        total ← total + j\n",
            "        j ↑\n",
            "    }\n",
            "    return total\n",
            "}\n",
            "main {\n",
            "    let signed _x ← sum_from(1, 4)\n",
            "}\n",
        ),
    )
    .expect("write unit_step fixture");

    let emitted =
        super::imp::emit_linked_lir_document(&src, lir_test_config_with_norma(), false, None)
            .expect("emit linked LIR should succeed with warnings");
    assert!(
        emitted.text.starts_with("+++ sexp lir\n"),
        "{}",
        emitted.text
    );
    let combined = emitted.warnings.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: emit_lir returns rendered diagnostic strings with locale prose.
    assert!(
        combined.contains("W0072"),
        "expected W0072 warning in stderr diagnostics: {combined}"
    );
    assert!(
        combined.contains("for range i ‥ end let j"),
        "expected localized help prose in W0072 warning: {combined}"
    );

    // Error diagnostics must also render locale-pack prose rather than bare code + source.
    let err_src = dir.path().join("runtime_shape.fab");
    fs::write(
        &err_src,
        concat!(
            "+++ toml\n",
            "locale = \"en\"\n\n",
            "+++ faber\n",
            "import from \"norma:console\"\n",
            "fn conv<size N, size K>(list<b8> raw) → tensor<f32, [N, K]> ⇥ string {\n",
            "    do {\n",
            "        return raw ↦ tensor<f32, [N, K]> via le\n",
            "    }\n",
            "    catch err {\n",
            "        throw \"bad: §\"(err)\n",
            "    }\n",
            "}\n",
            "main {\n",
            "    let list<b8> raw ← |00 00 80 3f|\n",
            "    let size A ← 1\n",
            "    let size B ← 1\n",
            "    do {\n",
            "        let tensor<f32, [size A, size B]> t ← conv(raw)\n",
            "        console.out ⇇ \"§\\n\"(t[[0, 0]])\n",
            "    }\n",
            "    catch err {\n",
            "        console.out ⇇ \"§\\n\"(err)\n",
            "    }\n",
            "}\n",
        ),
    )
    .expect("write runtime_shape fixture");
    let errors =
        super::imp::emit_linked_lir_document(&err_src, lir_test_config_with_norma(), false, None)
            .expect_err("return-only runtime shape must fail with E0499");
    let err_combined = errors.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: emit_lir returns rendered diagnostic strings with locale prose.
    assert!(
        err_combined.contains("E0499"),
        "expected E0499 in error diagnostics: {err_combined}"
    );
    assert!(
        err_combined.contains("runtime generic shape has no stable formal carrier witness"),
        "expected localized message prose in E0499 error: {err_combined}"
    );
}

#[test]
fn emit_lir_host_cache_does_not_drop_warnings_on_repeated_runs() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use radix::program::ir_cache::{CacheControlMode, HostLirWireFamily};

    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("warn.fab");
    fs::write(&src, LIR_FIXTURE).expect("write fixture");
    let store_dir = dir.path().join("store");
    let config = package::product_locale_base().with_target(super::imp::default_lir_target());
    let target = radix_lir::Target::clif_host();
    let build_id = Some("git:test-n1a".to_owned());
    let fresh =
        radix::services::emit_portable_lir_document("warn.fab", LIR_FIXTURE, config.clone())
            .expect("fresh emit")
            .text;
    let calls = AtomicUsize::new(0);
    let expected_warning = "warning[W0072]: warn.fab:1: counter loop".to_owned();

    let first = super::imp::emit_lir_with_host_cache_family(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Linked,
        HostLirWireFamily::Legacy,
        &target,
        None,
        build_id.clone(),
        Some(&store_dir),
        || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(super::imp::EmittedLirDocument {
                text: fresh.clone(),
                warnings: vec![expected_warning.clone()],
            })
        },
    )
    .expect("first warned emit");
    assert_eq!(first.text, fresh);
    assert_eq!(first.warnings, vec![expected_warning.clone()]);
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let second = super::imp::emit_lir_with_host_cache_family(
        Some(CacheControlMode::Enabled),
        &src,
        &config,
        HostLirRoute::Linked,
        HostLirWireFamily::Legacy,
        &target,
        None,
        build_id,
        Some(&store_dir),
        || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(super::imp::EmittedLirDocument {
                text: fresh.clone(),
                warnings: vec![expected_warning.clone()],
            })
        },
    )
    .expect("second warned emit");
    assert_eq!(second.text, fresh);
    assert_eq!(second.warnings, vec![expected_warning]);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn emit_linked_lir_rejects_evm_contract_target_mismatch() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("contract.fab");
    fs::write(
        &src,
        concat!(
            "+++ toml\n",
            "locale = \"en\"\n\n",
            "+++ faber\n",
            "@ contract { target = \"evm\" }\n",
            "class Arithmetic {\n",
            "    @ public\n",
            "    fn add(signed a, signed b) → signed { return a + b }\n",
            "}\n",
            "main {}\n",
        ),
    )
    .expect("write contract fixture");

    let errors =
        super::imp::emit_linked_lir_document(&src, lir_test_config_with_norma(), false, None)
            .expect_err("EVM contract must be refused by emit_lir");
    let combined = errors.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: emit_lir returns rendered diagnostic strings.
    assert!(
        combined.contains("E0489"),
        "expected E0489 contract target mismatch: {combined}"
    );
}

#[test]
fn emit_linked_lir_uses_mir_clif_and_admits_dynamic_range_lockstep() {
    assert_eq!(
        super::imp::default_lir_target(),
        radix::module::codegen::Target::MirClif
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("lockstep.fab");
    fs::write(
        &src,
        concat!(
            "+++ toml\n",
            "locale = \"en\"\n\n",
            "+++ faber\n",
            "import from \"norma:console\"\n",
            "fn bound(signed n) → signed { return n }\n",
            "main {\n",
            "    for exclusive bound(3) step 2 with exclusive bound(2) let i with j {\n",
            "        console.out ⇇ \"§ §\\n\"(\"§\"(i), \"§\"(j))\n",
            "    }\n",
            "}\n",
        ),
    )
    .expect("write lockstep fixture");

    let emitted =
        super::imp::emit_linked_lir_document(&src, lir_test_config_with_norma(), false, None)
            .expect("MirClif emit_lir must admit dynamic range lockstep");
    assert!(
        emitted.text.starts_with("+++ sexp lir\n"),
        "{}",
        emitted.text
    );
}

#[test]
fn emit_portable_lir_honors_mir_clif_and_admits_dynamic_range_lockstep() {
    let source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n\n",
        "+++ faber\n",
        "fn bound(signed n) → signed { return n }\n",
        "main {\n",
        "    mut signed total ← 0\n",
        "    for exclusive bound(3) step 2 with exclusive bound(2) let i with j {\n",
        "        total ← total + i + j\n",
        "    }\n",
        "}\n",
    );
    let config = package::product_locale_base().with_target(super::imp::default_lir_target());
    let emitted = super::imp::emit_portable_lir_with_diagnostics(
        "<stdin>", source, None, config, false, None,
    )
    .expect("portable/stdin LIR must honor MirClif for dynamic range lockstep");
    assert!(
        emitted.text.starts_with("+++ sexp lir\n"),
        "{}",
        emitted.text
    );
}

#[test]
fn emit_portable_lir_rejects_evm_contract_target_mismatch_with_locale_prose() {
    let source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n\n",
        "+++ faber\n",
        "@ contract { target = \"evm\" }\n",
        "class Arithmetic {\n",
        "    @ public\n",
        "    fn add(signed a, signed b) → signed { return a + b }\n",
        "}\n",
        "main {}\n",
    );
    let config = package::product_locale_base().with_target(super::imp::default_lir_target());
    let errors = super::imp::emit_portable_lir_with_diagnostics(
        "<stdin>", source, None, config, false, None,
    )
    .expect_err("portable/stdin LIR must refuse EVM contract");
    let combined = errors.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: emit_lir returns rendered diagnostic strings.
    assert!(
        combined.contains("E0489"),
        "expected E0489 contract target mismatch: {combined}"
    );
    assert!(
        combined.contains("evm"),
        "expected localized contract-target prose naming evm: {combined}"
    );
    assert!(
        !combined.ends_with(": E0489"),
        "expected locale-pack rendered prose instead of raw code: {combined}"
    );
}

#[test]
fn emit_portable_lir_renders_locale_pack_prose_for_frontend_errors() {
    let source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n\n",
        "+++ faber\n",
        "main {\n",
        "    let signed x ← \"not-an-int\"\n",
        "}\n",
    );
    let config = package::product_locale_base().with_target(super::imp::default_lir_target());
    let errors = super::imp::emit_portable_lir_with_diagnostics(
        "<stdin>", source, None, config, false, None,
    )
    .expect_err("type mismatch must fail portable/stdin emit");
    let combined = errors.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: emit_lir returns rendered diagnostic strings with locale prose.
    assert!(
        combined.contains("E0900"),
        "expected E0900 initializer mismatch: {combined}"
    );
    assert!(
        !combined.ends_with(": E0900"),
        "expected locale-pack rendered prose instead of raw preformatted code: {combined}"
    );
    assert!(
        combined.contains("type")
            || combined.contains("initializer")
            || combined.contains("mismatch"),
        "expected localized prose in portable error: {combined}"
    );
}

#[test]
fn emit_portable_lir_uses_latin_frontmatter_locale_pack_without_explicit_locale() {
    let config = package::product_locale_base().with_target(super::imp::default_lir_target());

    // 1. Warning on stdin (`path = None`) with `locale = "la"` frontmatter.
    let warn_source = concat!(
        "+++ toml\n",
        "locale = \"la\"\n\n",
        "+++ faber\n",
        "functio summa_ab(signatus i, signatus finis) → signatus {\n",
        "    varia signatus summa ← 0\n",
        "    varia signatus j ← i\n",
        "    itera ∞ dum j ≺ finis {\n",
        "        summa ← summa + j\n",
        "        j ↑\n",
        "    }\n",
        "    redde summa\n",
        "}\n",
        "incipit {\n",
        "    sit signatus _x ← summa_ab(1, 4)\n",
        "}\n",
    );
    let emitted = super::imp::emit_portable_lir_with_diagnostics(
        "<stdin>",
        warn_source,
        None,
        config.clone(),
        false,
        None,
    )
    .expect("Latin unit-step loop emits LIR with W0072 warning");
    let warnings = emitted.warnings.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: verifies Latin locale-pack rendered W0072 output.
    assert!(warnings.contains("W0072"), "expected W0072: {warnings}");
    assert!(
        warnings.contains("haec iteratio"),
        "expected Latin W0072 prose from frontmatter locale: {warnings}"
    );
    assert!(
        !warnings.contains("this `for ∞` loop"),
        "must not fall back to English W0072 prose: {warnings}"
    );

    // 2. `@contract` error on stdin (`path = None`) with `locale = "la"` frontmatter.
    let contract_source = concat!(
        "+++ toml\n",
        "locale = \"la\"\n\n",
        "+++ faber\n",
        "@ contract { target = \"evm\" }\n",
        "genus Arithmetic {\n",
        "    @ publica\n",
        "    functio add(signatus a, signatus b) → signatus { redde a + b }\n",
        "}\n",
        "incipit {}\n",
    );
    let errors = super::imp::emit_portable_lir_with_diagnostics(
        "<stdin>",
        contract_source,
        None,
        config.clone(),
        false,
        None,
    )
    .expect_err("Latin EVM contract must be rejected with E0489");
    let combined = errors.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: verifies Latin locale-pack rendered E0489 output.
    assert!(combined.contains("E0489"), "expected E0489: {combined}");
    assert!(
        combined.contains("contractus destinationem"),
        "expected Latin E0489 prose from frontmatter locale: {combined}"
    );
    assert!(
        !combined.contains("contract requires target"),
        "must not fall back to English E0489 prose: {combined}"
    );

    // 3. Stamped-file route (`path = Some(...)`) with `locale = "la"` frontmatter.
    let dir = tempfile::tempdir().expect("tempdir");
    let stamped_path = dir.path().join("contract_la.fab");
    fs::write(&stamped_path, contract_source).expect("write Latin contract file");
    let file_errors = super::imp::emit_portable_lir_with_diagnostics(
        &stamped_path.display().to_string(),
        contract_source,
        Some(&stamped_path),
        config,
        false,
        None,
    )
    .expect_err("stamped Latin EVM contract must be rejected with E0489");
    let file_combined = file_errors.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: verifies Latin locale-pack rendered E0489 output for stamped file.
    assert!(
        file_combined.contains("E0489"),
        "expected E0489: {file_combined}"
    );
    assert!(
        file_combined.contains("contractus destinationem"),
        "expected Latin E0489 prose for stamped file: {file_combined}"
    );

    // 4. Linked-entry route (`emit_linked_lir_document`) with `locale = "la"` frontmatter.
    let warn_path = dir.path().join("warn_la.fab");
    fs::write(&warn_path, warn_source).expect("write Latin warning file");
    let linked_emitted =
        super::imp::emit_linked_lir_document(&warn_path, lir_test_config_with_norma(), false, None)
            .expect("linked Latin unit-step loop emits LIR with W0072 warning");
    let linked_warnings = linked_emitted.warnings.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: verifies Latin locale-pack rendered W0072 output for linked entry.
    assert!(
        linked_warnings.contains("W0072"),
        "expected W0072: {linked_warnings}"
    );
    assert!(
        linked_warnings.contains("haec iteratio"),
        "expected Latin W0072 prose for linked entry: {linked_warnings}"
    );
    assert!(
        !linked_warnings.contains("this `for ∞` loop"),
        "must not fall back to English W0072 prose on linked entry: {linked_warnings}"
    );

    let linked_errors = super::imp::emit_linked_lir_document(
        &stamped_path,
        lir_test_config_with_norma(),
        false,
        None,
    )
    .expect_err("linked Latin EVM contract must be rejected with E0489");
    let linked_err_combined = linked_errors.join("\n");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: verifies Latin locale-pack rendered E0489 output for linked entry.
    assert!(
        linked_err_combined.contains("E0489"),
        "expected E0489: {linked_err_combined}"
    );
    assert!(
        linked_err_combined.contains("contractus destinationem"),
        "expected Latin E0489 prose for linked entry: {linked_err_combined}"
    );
    assert!(
        !linked_err_combined.contains("contract requires target"),
        "must not fall back to English E0489 prose on linked entry: {linked_err_combined}"
    );
}
