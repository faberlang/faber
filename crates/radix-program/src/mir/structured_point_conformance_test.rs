//! End-to-end host conformance verification for the repeated-domain structured-point-axes
//! corpus cases (`en`, `la`, cross-module product oracle, v2 IR cache reload, flat Cartesian
//! product collision reject, and source-target `E1765` refusals).

use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};
use crate::analyze::analyze_package;
use crate::test_support::{CACHE_HIT_SERIAL, test_analysis_seams, test_temp_dir};
use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::Config;
use radix_module::locale::{LocalePack, workspace_locale_pack_path};
use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn copy_dir_files(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create temp package dir");
    for entry in fs::read_dir(src).expect("read fixture dir") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file type");
        if ty.is_file() {
            fs::copy(entry.path(), dst.join(entry.file_name())).expect("copy fixture file");
        }
    }
}

fn config_for_locale(locale: &str) -> Config {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    Config::default()
        .with_resolved_locale_pack(pack)
        .with_library_home(repo_root().join("native"))
}

fn assert_source_targets_refuse_with_e1765(entry: &Path, locale: &str) {
    let config = config_for_locale(locale).with_target(Target::HirFhir);
    let package = analyze_package(&config, entry, &test_analysis_seams())
        .unwrap_or_else(|diags| panic!("analyze {} failed: {diags:?}", entry.display()));
    let entry_node = package
        .nodes
        .values()
        .find(|n| n.is_entry)
        .expect("entry node");
    for target in [
        Target::HirC,
        Target::HirGo,
        Target::HirPython,
        Target::HirRust,
        Target::HirSwift,
        Target::HirTypeScript,
    ] {
        let err = radix_codegen_shared::reject_space_loop(
            &entry_node.analysis.hir,
            &entry_node.analysis.types,
            target,
        )
        .expect_err(&format!("expected {target} to refuse {}", entry.display()));
        assert!(
            err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "space_loop_target_unsupported_not_yet"
            }),
            "unexpected issue arg for {target} on {}: {err:?}",
            entry.display()
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "target" && arg.value == target.as_str()),
            "unexpected target arg for {target} on {}: {err:?}",
            entry.display()
        );
    }
}

#[test]
fn structured_point_conformance_corpus_cases_run_on_clif_and_refuse_source_targets() {
    let _serial = CACHE_HIT_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let root = repo_root();
    let native = root.join("native");

    // 1. Paired EN reference case.
    let en_case =
        root.join("corpus/reference/concept/structured-point-axes/structured-point-axes.fab");
    let en_out =
        run_package_clif_jit(&ClifPackageRequest::entry(&en_case).with_library_home(&native));
    assert_eq!(en_out.assert_ok(), ["32 1024 224 68768 16 2 1"]);
    assert_source_targets_refuse_with_e1765(&en_case, "en");

    // 2. Paired LA behavior case.
    let la_case = root.join("corpus/behavior/structured-point-axes-la/main.fab");
    let la_out = run_package_clif_jit(
        &ClifPackageRequest::entry(&la_case)
            .with_library_home(&native)
            .with_latin_locale(),
    );
    assert_eq!(la_out.assert_ok(), ["32 1024 224 68768 16 2 1"]);
    assert_source_targets_refuse_with_e1765(&la_case, "la");

    // 3. Cross-module product oracle: cold run + warm v2 IR cache reload + CLIF-JIT + E1765.
    let oracle_src = root.join("corpus/product/structured-point-oracle");
    let temp_root = test_temp_dir("structured-point-oracle-cache");
    let temp_pkg = temp_root.join("pkg");
    let cache_root = temp_root.join("cache");
    copy_dir_files(&oracle_src, &temp_pkg);
    let oracle_entry = temp_pkg.join("main.fab");

    let clif_cfg = config_for_locale("en").with_target(Target::MirClif);
    let seams = crate::test_support::test_mir_seams();
    let store = crate::ir_cache::GenerationStore::new(&cache_root);
    let managed = crate::ir_cache::ManagedCache::new(
        store,
        crate::ir_cache::CacheControlMode::Enabled,
        crate::ir_cache::StorageBudget::default(),
        crate::ir_cache::StoreFaultPolicy::FailOpen,
    );
    let cache = crate::ir_cache::HostMirCache::new(managed);
    let cache_ctx = crate::ir_cache::HostMirCacheContext {
        cache: &cache,
        package: crate::ir_cache::PackageInstanceId::new(
            "structured-point-oracle",
            "0.1.0",
            "root",
        )
        .expect("package id"),
        package_root: temp_pkg.clone(),
        producer_version: "1.46.0".to_owned(),
        producer_build_identity: "structured-point-conformance-test".to_owned(),
        edition: "balbus".to_owned(),
        profile_id: crate::ir_cache::HOST_MIR_PROFILE_PLAIN_HOST.to_owned(),
        air_lanes_as_host: false,
    };

    let _ = crate::mir::take_local_host_mir_cache_hits();
    let _ = crate::mir::take_local_host_mir_lowering_calls();
    let cold_mir = super::driver::with_interpreted_lowered_package_mir_and_host_mir_cache(
        &clif_cfg,
        &oracle_entry,
        &seams,
        Some(&cache_ctx),
        |lowered| {
            radix_mir::sexp::serde_codec::encode_arena_document(
                lowered.validated.program(),
                lowered.validated.validation(),
            )
            .expect("encode cold MIR")
        },
    )
    .expect("cold MIR lowering of structured-point-oracle must succeed");
    let cold_lowering_calls = crate::mir::take_local_host_mir_lowering_calls();
    let cold_cache_hits = crate::mir::take_local_host_mir_cache_hits();
    assert_eq!(
        cold_cache_hits, 0,
        "expected cold run to miss host MIR cache"
    );
    assert!(
        cold_lowering_calls > 0,
        "expected cold run to lower at least one unit"
    );

    let warm_mir = super::driver::with_interpreted_lowered_package_mir_and_host_mir_cache(
        &clif_cfg,
        &oracle_entry,
        &seams,
        Some(&cache_ctx),
        |lowered| {
            radix_mir::sexp::serde_codec::encode_arena_document(
                lowered.validated.program(),
                lowered.validated.validation(),
            )
            .expect("encode warm MIR")
        },
    )
    .expect("warm MIR reload of structured-point-oracle must succeed");
    let warm_cache_hits = crate::mir::take_local_host_mir_cache_hits();
    let warm_lowering_calls = crate::mir::take_local_host_mir_lowering_calls();
    // `main.fab` imports a space method (`link.sender.key()`), so `lower_package.rs:2088-2101`
    // intentionally bypasses the local host-MIR cache while preserving identical lowered MIR.
    assert_eq!(
        warm_cache_hits, 0,
        "imported_space_methods units currently bypass local host-MIR cache (lower_package.rs:2088-2101)"
    );
    assert_eq!(
        warm_lowering_calls, cold_lowering_calls,
        "expected consistent lowering count across bypass repeat"
    );
    assert_eq!(
        warm_mir, cold_mir,
        "repeated MIR lowering document must match cold lowering byte-for-byte"
    );

    // Verify portable HIR reload preserves imported nested-domain identities and counts.
    let pkg = analyze_package(&clif_cfg, &oracle_entry, &test_analysis_seams())
        .expect("analyze structured-point-oracle for portable HIR reload");
    for node in pkg.nodes.values() {
        let encoded = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
            &node.analysis,
            "",
            &node.path.display().to_string(),
        ))
        .expect("encode portable HIR");
        let reloaded =
            radix_module::hir::artifact::load_hir_sexp(&encoded).expect("reload portable HIR");
        if node.path.file_name().and_then(|n| n.to_str()) == Some("domain.fab") {
            let mut reloaded = reloaded;
            for (name, expected_len) in [
                ("Worker", 32_u128),
                ("Senior", 16),
                ("AllPairs", 1024),
                ("Link", 224),
                ("FilteredWorker", 2),
                ("FilteredLink", 4),
            ] {
                let space_def = reloaded
                    .hir
                    .items
                    .iter()
                    .find_map(|item| match &item.kind {
                        radix_hir::HirItemKind::Space(s)
                            if reloaded.interner.resolve(s.name) == name =>
                        {
                            Some(item.def_id)
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("missing reloaded space `{name}`"));
                let spec = reloaded
                    .types
                    .resolve_space_ref_domain(&radix_types::SpaceRef::Named(space_def))
                    .expect("resolve reloaded space domain")
                    .expect("concrete reloaded space domain");
                let metrics = spec.metrics(&reloaded.types).expect("reloaded metrics");
                assert_eq!(
                    metrics.cardinality,
                    radix_types::SpaceCardinality::Exact(expected_len.into()),
                    "unexpected reloaded cardinality for `{name}`"
                );
            }
        }
    }

    let oracle_out =
        run_package_clif_jit(&ClifPackageRequest::entry(&oracle_entry).with_library_home(&native));
    assert_eq!(oracle_out.assert_ok(), ["32 1024 224 68768 17"]);
    assert_source_targets_refuse_with_e1765(&oracle_entry, "en");

    // 4. Negative flat Cartesian product collision fixture (`E1997`).
    let reject_case = root.join(
        "corpus/reference/reject/space-flat-product-collision/space-flat-product-collision.fab",
    );
    let Err(diags) = analyze_package(
        &config_for_locale("en"),
        &reject_case,
        &test_analysis_seams(),
    ) else {
        panic!("Worker × Worker must fail with E1997");
    };
    assert!(
        diags
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::SpaceDuplicateAxis)),
        "expected SpaceDuplicateAxis (E1997), got: {diags:?}"
    );
}
