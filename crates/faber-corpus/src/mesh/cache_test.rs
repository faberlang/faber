use super::*;
use faber_cli_core::package;
use radix::module::driver::DiagnosticPolicy;
use radix::program::ir_cache::{ENVELOPE_HEADER_LEN, ENVELOPE_MAGIC};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

fn single_file_cfg() -> Config {
    package::product_locale_base().with_target(Target::HirFhir)
}

fn write_single_fab(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    fs::canonicalize(&path).unwrap()
}

fn write_two_module_pkg(dir: &Path, helper_val: i64) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"mesh-cache-pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        src.join("helper.fab"),
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\n@ public\nfn answer() → signed {{\n    return {helper_val}\n}}\n"),
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\" let h\n\nmain {\n    assert h.answer() ≡ 7\n}\n",
    )
    .unwrap();
    fs::canonicalize(dir).unwrap()
}

fn find_blob_files(root: &Path) -> Vec<PathBuf> {
    let blobs_dir = root.join("blobs");
    let mut out = Vec::new();
    let Ok(shards) = fs::read_dir(&blobs_dir) else {
        return out;
    };
    for shard in shards.flatten() {
        if let Ok(files) = fs::read_dir(shard.path()) {
            for f in files.flatten() {
                if f.path().is_file() {
                    out.push(f.path());
                }
            }
        }
    }
    out
}

#[test]
fn single_file_cold_then_warm_hit_zero_reanalysis_and_fbrb_envelope() {
    let src_dir = tempfile::TempDir::new().unwrap();
    let cache_dir = tempfile::TempDir::new().unwrap();
    let entry = write_single_fab(
        src_dir.path(),
        "sample.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"§\\n\"(42)\n}\n",
    );
    let cfg = single_file_cfg();
    let profile = CacheProfile::default();
    let seams = package::faber_analysis_seams();

    let cold = load_or_analyze_case(
        cache_dir.path(),
        "sample.fab",
        &entry,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(cold.telemetry.status, CacheStatus::Miss);
    assert_eq!(
        cold.telemetry.miss_reason,
        Some(CacheMissReason::Cold),
        "cold multi-file miss_reason unexpected"
    );
    assert_eq!(cold.telemetry.miss_reason, Some(CacheMissReason::Cold));
    assert_eq!(cold.frontend_analyses, 1);
    assert!(!cold.telemetry.verdicts_reused);

    assert!(
        cold.graph.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        cold.graph.diagnostics
    );
    // Every published V2Store blob uses the FBRB envelope header.
    let blobs = find_blob_files(cache_dir.path());
    assert!(!blobs.is_empty(), "expected V2Store blobs on disk");
    for blob in &blobs {
        let bytes = fs::read(blob).unwrap();
        assert!(bytes.len() >= ENVELOPE_HEADER_LEN);
        assert_eq!(&bytes[..4], &ENVELOPE_MAGIC);
    }

    let warm = load_or_analyze_case(
        cache_dir.path(),
        "sample.fab",
        &entry,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(
        warm.telemetry.status,
        CacheStatus::Hit,
        "warm miss_reason: {:?}",
        warm.telemetry.miss_reason
    );
    assert_eq!(warm.frontend_analyses, 0);
    assert_eq!(warm.telemetry.skipped_modules, 1);
    assert!(!warm.telemetry.verdicts_reused);
    assert!(warm.graph.entry.is_some());
    assert!(warm.graph.nodes.len() >= cold.graph.nodes.len());
    assert!(!cold.graph.spec.manifest_backed);
    assert_eq!(
        warm.graph.spec.manifest_backed,
        cold.graph.spec.manifest_backed
    );
}

#[test]
fn multi_file_package_cold_then_warm_hit_and_leaf_edit_invalidates() {
    let pkg_dir = tempfile::TempDir::new().unwrap();
    let cache_dir = tempfile::TempDir::new().unwrap();
    let pkg = write_two_module_pkg(pkg_dir.path(), 7);
    let cfg = single_file_cfg();
    let profile = CacheProfile::default();
    let seams = package::faber_analysis_seams();

    let cold =
        load_or_analyze_case(cache_dir.path(), "mesh-pkg", &pkg, &cfg, &profile, &seams).unwrap();
    assert!(
        cold.graph.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        cold.graph.diagnostics
    );
    assert_eq!(cold.telemetry.status, CacheStatus::Miss);
    assert_eq!(
        cold.telemetry.miss_reason,
        Some(CacheMissReason::Cold),
        "cold multi-file miss_reason unexpected"
    );
    assert_eq!(cold.frontend_analyses, 2);
    assert!(!cold.telemetry.verdicts_reused);

    let warm =
        load_or_analyze_case(cache_dir.path(), "mesh-pkg", &pkg, &cfg, &profile, &seams).unwrap();
    assert_eq!(
        warm.telemetry.status,
        CacheStatus::Hit,
        "warm miss_reason: {:?}",
        warm.telemetry.miss_reason
    );
    assert_eq!(warm.frontend_analyses, 0);
    assert_eq!(warm.telemetry.skipped_modules, 2);
    assert!(!warm.telemetry.verdicts_reused);
    assert!(cold.graph.spec.manifest_backed);
    assert_eq!(
        warm.graph.spec.manifest_backed,
        cold.graph.spec.manifest_backed
    );

    // Edit helper body; cache must miss and never serve stale IR.
    fs::write(
        pkg.join("src/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\n@ public\nfn answer() → signed {\n    return 99\n}\n",
    )
    .unwrap();
    let edited =
        load_or_analyze_case(cache_dir.path(), "mesh-pkg", &pkg, &cfg, &profile, &seams).unwrap();
    assert_eq!(edited.telemetry.status, CacheStatus::Miss);
    assert!(matches!(
        edited.telemetry.miss_reason,
        Some(CacheMissReason::ChangedModule { .. })
    ));
    assert!(!edited.telemetry.verdicts_reused);
}

#[test]
fn concurrent_readers_share_v2_store_without_error() {
    let src_dir = tempfile::TempDir::new().unwrap();
    let cache_dir = tempfile::TempDir::new().unwrap();
    let entry = write_single_fab(
        src_dir.path(),
        "concurrent.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"§\\n\"(123)\n}\n",
    );
    let cfg = single_file_cfg();
    let profile = CacheProfile::default();
    let seams = package::faber_analysis_seams();

    let cold = load_or_analyze_case(
        cache_dir.path(),
        "concurrent.fab",
        &entry,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(cold.telemetry.status, CacheStatus::Miss);
    assert_eq!(
        cold.telemetry.miss_reason,
        Some(CacheMissReason::Cold),
        "cold multi-file miss_reason unexpected"
    );

    let cache_root = Arc::new(cache_dir.path().to_path_buf());
    let entry_path = Arc::new(entry);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let cache_root = Arc::clone(&cache_root);
        let entry_path = Arc::clone(&entry_path);
        handles.push(thread::spawn(move || {
            let cfg = single_file_cfg();
            let seams = package::faber_analysis_seams();
            let hit = load_or_analyze_case(
                &cache_root,
                "concurrent.fab",
                &entry_path,
                &cfg,
                &CacheProfile::default(),
                &seams,
            )
            .unwrap();
            assert_eq!(hit.telemetry.status, CacheStatus::Hit);
            assert_eq!(hit.frontend_analyses, 0);
            assert!(!hit.telemetry.verdicts_reused);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn refuses_cache_root_inside_corpus_and_invalidates_on_policy_change() {
    let src_dir = tempfile::TempDir::new().unwrap();
    let bad_root = src_dir.path().join("corpus").join("ir-cache");
    let entry = write_single_fab(
        src_dir.path(),
        "policy.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"§\\n\"(1)\n}\n",
    );
    let cfg = single_file_cfg();
    let seams = package::faber_analysis_seams();

    let refused = load_or_analyze_case(
        &bad_root,
        "policy.fab",
        &entry,
        &cfg,
        &CacheProfile::default(),
        &seams,
    )
    .unwrap();
    assert_eq!(refused.telemetry.status, CacheStatus::Miss);
    assert!(matches!(
        refused.telemetry.miss_reason,
        Some(CacheMissReason::StoreError { .. })
    ));
    assert!(!bad_root.exists(), "must never create files inside corpus/");

    let good_cache = tempfile::TempDir::new().unwrap();
    let profile_a = CacheProfile::default();
    let _ = load_or_analyze_case(
        good_cache.path(),
        "policy.fab",
        &entry,
        &cfg,
        &profile_a,
        &seams,
    )
    .unwrap();

    // Changing diagnostic policy yields a clean miss, not a stale hit.
    let mut cfg_b = cfg;
    cfg_b.diagnostic_policy = DiagnosticPolicy {
        deny_warnings: true,
        ..DiagnosticPolicy::default()
    };
    let miss = load_or_analyze_case(
        good_cache.path(),
        "policy.fab",
        &entry,
        &cfg_b,
        &profile_a,
        &seams,
    )
    .unwrap();
    assert_eq!(miss.telemetry.status, CacheStatus::Miss);
    assert!(!miss.telemetry.verdicts_reused);
}

#[test]
fn corrupt_blob_fails_closed_to_miss_and_recovers() {
    let src_dir = tempfile::TempDir::new().unwrap();
    let cache_dir = tempfile::TempDir::new().unwrap();
    let entry = write_single_fab(
        src_dir.path(),
        "corrupt.fab",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"§\\n\"(5)\n}\n",
    );
    let cfg = single_file_cfg();
    let profile = CacheProfile::default();
    let seams = package::faber_analysis_seams();

    let cold = load_or_analyze_case(
        cache_dir.path(),
        "corrupt.fab",
        &entry,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(cold.telemetry.status, CacheStatus::Miss);
    assert_eq!(
        cold.telemetry.miss_reason,
        Some(CacheMissReason::Cold),
        "cold multi-file miss_reason unexpected"
    );

    // Corrupt every blob file on disk to simulate truncation/tampering.
    let blobs = find_blob_files(cache_dir.path());
    assert!(!blobs.is_empty());
    for blob in blobs {
        fs::write(&blob, b"corrupt-bytes").unwrap();
    }

    let recovered = load_or_analyze_case(
        cache_dir.path(),
        "corrupt.fab",
        &entry,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(recovered.telemetry.status, CacheStatus::Miss);
    assert!(matches!(
        recovered.telemetry.miss_reason,
        Some(CacheMissReason::CorruptEntry { .. })
    ));
    assert_eq!(recovered.frontend_analyses, 1);
    assert!(!recovered.telemetry.verdicts_reused);
}

#[test]
fn identical_content_at_distinct_paths_do_not_collide_in_single_file_cache() {
    let dir_a = tempfile::TempDir::new().unwrap();
    let dir_b = tempfile::TempDir::new().unwrap();
    let cache_dir = tempfile::TempDir::new().unwrap();
    let src = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"§\\n\"(7)\n}\n";
    let entry_a = write_single_fab(dir_a.path(), "f002_foo.fab", src);
    let entry_b = write_single_fab(dir_b.path(), "f020_foo.fab", src);
    let cfg = single_file_cfg();
    let profile = CacheProfile::default();
    let seams = package::faber_analysis_seams();

    let cold_a = load_or_analyze_case(
        cache_dir.path(),
        "f002_foo.fab",
        &entry_a,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(cold_a.telemetry.status, CacheStatus::Miss);

    let cold_b = load_or_analyze_case(
        cache_dir.path(),
        "f020_foo.fab",
        &entry_b,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(cold_b.telemetry.status, CacheStatus::Miss);
    assert_eq!(cold_b.frontend_analyses, 1);

    let warm_b = load_or_analyze_case(
        cache_dir.path(),
        "f020_foo.fab",
        &entry_b,
        &cfg,
        &profile,
        &seams,
    )
    .unwrap();
    assert_eq!(warm_b.telemetry.status, CacheStatus::Hit);
    let entry_node = warm_b
        .graph
        .nodes
        .get(&warm_b.graph.entry.unwrap())
        .unwrap();
    assert_eq!(entry_node.path, entry_b);
}
