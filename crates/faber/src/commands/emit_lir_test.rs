use std::fs::{self, File};

use faber_cli::{exit_status, package};
use radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES;

use super::imp::refresh_portable_lir_cache_file;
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
            .join("lib")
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

fn validate_lir_sexp_bytes(bytes: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|err| format!("invalid UTF-8: {err}"))?;
    let payload = text
        .strip_prefix("+++ sexp lir\n")
        .ok_or_else(|| "missing standalone `+++ sexp lir` header".to_owned())?;
    let program = radix_lir::sexp::decode(payload).map_err(|err| err.to_string())?;
    radix_lir::validate(&program).map_err(|errors| {
        errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    Ok(())
}

#[test]
fn host_lir_cache_matches_clif_host_target_and_revalidates_against_fresh_emit() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use radix::program::ir_cache::{
        CacheControlMode, GenerationStore, HOST_LIR_CACHE_SCHEMA_VERSION, HostLirAbiProfile,
        HostLirCache, HostLirCacheKey, HostLirCacheKeyError, HostLirCacheKeyInputs, HostLirEndian,
        HostLirLookupOutcome, HostLirLoweringSettings, HostLirMissReason, LogicalModuleId,
        ManagedCache, PackageInstanceId, PayloadEncoding, Sha256Hex, StorageBudget,
        StoreFaultPolicy,
    };

    // Guard against drift between radix-program's default ABI profile and radix-lir's clif-host.
    let target = radix_lir::Target::clif_host();
    let abi = HostLirAbiProfile::clif_host();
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

    // Package LIR transport remains disabled.
    let mut pkg_lir = base.clone();
    pkg_lir.package_transport = true;
    assert_eq!(
        HostLirCacheKey::derive(&pkg_lir).expect_err("package LIR stays disabled"),
        HostLirCacheKeyError::PackageLirDisabled
    );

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
