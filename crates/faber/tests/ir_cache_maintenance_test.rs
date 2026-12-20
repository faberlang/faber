//! End-to-end CLI tests for `faber clean --ir-cache`, pin protection, and bounded GC (#614).
#![cfg(all(unix, feature = "hir-fhir"))]

use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use radix::program::ir_cache::{
    ArtifactTier, COMMIT_LOCK_FILE_NAME, DerivationKey, EntryMetadata, GenerationManifest,
    GenerationStore, HirInitMode, LogicalModuleId, ModuleArtifactRecord, PackageInstanceId,
    PayloadEncoding, ProviderCarriageMode, STORE_V2_RELATIVE_ROOT, Sha256Hex, StorageBudget,
    TierPolicy, TierProfile, V2HeadRoute, V2LockContentionStatus, V2Store, maybe_collect_garbage,
    measure_store_bytes_if_exists,
};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";

fn write_wasm_plugin(dir: &Path, launch_log: Option<&Path>, extra_body: &str) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let touch = launch_log.map_or_else(String::new, |path| {
        format!("  printf 'launch\\n' >> '{}'\n", path.display())
    });
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n{touch}{extra_body}  printf '\\000asm\\001\\000\\000\\000ok'\nfi\n"
    );
    let path = dir.join("faber-emit-wasm");
    fs::write(&path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn write_minimal_package(root: &Path) {
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"clean_demo\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\nimport from \"norma:console\" let console\nmain {\n  console.print(\"ok\")\n}\n",
    )
    .unwrap();
}

fn faber_cmd(plugin_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    let paths = [plugin_dir, Path::new("/usr/bin"), Path::new("/bin")];
    cmd.env("HOME", plugin_dir);
    cmd.env("PATH", std::env::join_paths(paths).unwrap());
    cmd.env_remove(PHASE_COUNTS_ENV);
    cmd.env_remove(IR_CACHE_ENV);
    cmd.env_remove(IR_CACHE_BYPASS_ENV);
    cmd
}

fn cache_root(pkg: &Path) -> PathBuf {
    pkg.join(STORE_V2_RELATIVE_ROOT)
}

fn count_files_with_ext(dir: &Path, ext: &str) -> usize {
    if !dir.is_dir() {
        return 0;
    }
    let mut count = 0usize;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some(ext) {
                count += 1;
            }
        }
    }
    count
}

fn read_launch_count(path: &Path) -> usize {
    fs::read_to_string(path).map_or(0, |text| text.lines().count())
}

#[test]
fn clean_ir_cache_requires_flag_and_leaves_default_builds_opt_in() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, None, "");
    write_minimal_package(&pkg);

    // Missing --ir-cache flag must fail with EX_USAGE (64).
    let missing_flag = faber_cmd(&plugin_dir)
        .args(["clean"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(missing_flag.status.code(), Some(64));

    // Default build with FABER_IR_CACHE unset must remain opt-in and create no cache store.
    let build = faber_cmd(&plugin_dir)
        .args(["build", "--target", "wasm", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "default build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(!cache_root(&pkg).exists());

    // Running clean --ir-cache on an absent store succeeds without creating directories.
    let clean_absent = faber_cmd(&plugin_dir)
        .args(["clean", "--ir-cache"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        clean_absent.status.success(),
        "clean on absent store failed: {}",
        String::from_utf8_lossy(&clean_absent.stderr)
    );
    assert!(!cache_root(&pkg).exists());
}

#[test]
fn clean_ir_cache_removes_ir_and_outputs_without_touching_sources_or_unrelated_target() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let out_dir = dir.path().join("out");
    let launch_log = dir.path().join("launches.log");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, Some(&launch_log), "");
    write_minimal_package(&pkg);

    // Unrelated authored source and sibling target/ files must never be modified or removed.
    let extra_src = pkg.join("src/notes.txt");
    let debug_bin = pkg.join("target/debug/app");
    let hir_file = pkg.join("target/faber-hir/src/main.fab");
    let faber_sibling = pkg.join("target/faber/sibling.txt");
    for path in [&debug_bin, &hir_file, &faber_sibling] {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
    }
    fs::write(&extra_src, b"authored notes").unwrap();
    fs::write(&debug_bin, b"debug binary").unwrap();
    fs::write(&hir_file, b"portable hir").unwrap();
    fs::write(&faber_sibling, b"sibling file").unwrap();
    let main_before = fs::read(pkg.join("src/main.fab")).unwrap();
    let manifest_before = fs::read(pkg.join("faber.toml")).unwrap();

    // Cold cached build populates both IR store and outputs/.
    let build1 = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["build", "--target", "wasm", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        build1.status.success(),
        "cold cached build failed: {}",
        String::from_utf8_lossy(&build1.stderr)
    );
    assert_eq!(read_launch_count(&launch_log), 1);

    let root = cache_root(&pkg);
    assert!(root.join("heads/wasm-build.json").is_file());
    assert!(count_files_with_ext(&root.join("generations"), "json") >= 1);
    assert!(count_files_with_ext(&root.join("blobs"), "blob") >= 1);
    assert!(count_files_with_ext(&root.join("outputs/index"), "json") >= 1);
    assert!(count_files_with_ext(&root.join("outputs/blobs"), "blob") >= 1);

    // Run `faber clean --ir-cache <pkg>`.
    let clean = faber_cmd(&plugin_dir)
        .args(["clean", "--ir-cache"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        clean.status.success(),
        "clean failed: {}",
        String::from_utf8_lossy(&clean.stderr)
    );

    // Store data and outputs/ are removed while commit.lock stays intact.
    assert!(!root.join("heads/wasm-build.json").exists());
    assert_eq!(count_files_with_ext(&root.join("generations"), "json"), 0);
    assert_eq!(count_files_with_ext(&root.join("blobs"), "blob"), 0);
    assert!(!root.join("outputs").exists());
    assert!(root.join(COMMIT_LOCK_FILE_NAME).is_file());
    assert_eq!(V2Store::new(&root).measure_bytes_if_exists().unwrap(), 0);

    // Authored sources and unrelated target/ files are untouched.
    assert_eq!(fs::read(pkg.join("src/main.fab")).unwrap(), main_before);
    assert_eq!(fs::read(pkg.join("faber.toml")).unwrap(), manifest_before);
    assert_eq!(fs::read(&extra_src).unwrap(), b"authored notes");
    assert_eq!(fs::read(&debug_bin).unwrap(), b"debug binary");
    assert_eq!(fs::read(&hir_file).unwrap(), b"portable hir");
    assert_eq!(fs::read(&faber_sibling).unwrap(), b"sibling file");

    // Next cached build must miss and re-launch the emitter plugin.
    let build2 = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["build", "--target", "wasm", "--out-dir"])
        .arg(dir.path().join("out2"))
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        build2.status.success(),
        "post-clean build failed: {}",
        String::from_utf8_lossy(&build2.stderr)
    );
    assert_eq!(read_launch_count(&launch_log), 2);
}

#[test]
fn clean_ir_cache_preserves_active_reader_pin_and_outputs_then_reclaims_after_release() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let out_dir = dir.path().join("out");
    let counts_path = dir.path().join("warm-counts.json");
    let ready = dir.path().join("reader.ready");
    let release = dir.path().join("reader.release");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_minimal_package(&pkg);

    // Cold build (fast plugin) populates both IR store and outputs/.
    write_wasm_plugin(&plugin_dir, None, "");
    let cold = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["build", "--target", "wasm", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        cold.status.success(),
        "cold build failed: {}",
        String::from_utf8_lossy(&cold.stderr)
    );

    // Swap in a blocking plugin for `build` (same Build route, different plugin bytes so L1 output
    // key misses while L2 IR exact-hit matches and holds an active ReaderPin during plugin execution).
    let block_script = format!(
        "  printf 'ready' > '{ready}'\n  while [ ! -f '{release}' ]; do sleep 0.02; done\n",
        ready = ready.display(),
        release = release.display()
    );
    write_wasm_plugin(&plugin_dir, None, &block_script);

    let pkg_clone = pkg.clone();
    let plugin_dir_clone = plugin_dir.clone();
    let counts_clone = counts_path.clone();
    let out_warm = dir.path().join("out-warm");
    let reader = std::thread::spawn(move || {
        faber_cmd(&plugin_dir_clone)
            .env(IR_CACHE_ENV, "1")
            .env(PHASE_COUNTS_ENV, &counts_clone)
            .args(["build", "--target", "wasm", "--out-dir"])
            .arg(&out_warm)
            .arg(&pkg_clone)
            .output()
            .unwrap()
    });

    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready.exists() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for pinned reader plugin"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    let root = cache_root(&pkg);
    let v2_store = V2Store::new(&root);
    assert!(!root.join("pins").exists(), "v2 must not create pins/");
    assert_eq!(
        v2_store.probe_locks().lifetime,
        V2LockContentionStatus::Contended
    );

    // Run `faber clean --ir-cache` while reader holds shared lifetime.lock: head and outputs/ must survive.
    let during = faber_cmd(&plugin_dir)
        .args(["clean", "--ir-cache"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        during.status.success(),
        "clean during active lock failed: {}",
        String::from_utf8_lossy(&during.stderr)
    );
    assert!(root.join("heads/wasm-build.json").is_file());
    assert!(count_files_with_ext(&root.join("outputs/index"), "json") >= 1);
    assert!(count_files_with_ext(&root.join("outputs/blobs"), "blob") >= 1);

    // Release reader and verify it completed as an exact L2 hit.
    fs::write(&release, b"go").unwrap();
    let warm = reader.join().unwrap();
    assert!(
        warm.status.success(),
        "pinned reader failed: {}",
        String::from_utf8_lossy(&warm.stderr)
    );
    let counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(counts["preflight"]["analyses"], 0);

    // Once the reader exits and drops its lock, clean reclaims head, blobs, and outputs/.
    let after = faber_cmd(&plugin_dir)
        .args(["clean", "--ir-cache"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        after.status.success(),
        "clean after release failed: {}",
        String::from_utf8_lossy(&after.stderr)
    );
    assert!(!root.join("heads/wasm-build.json").exists());
    assert!(!root.join("outputs").exists());
    assert_eq!(v2_store.measure_bytes_if_exists().unwrap(), 0);
}

#[test]
fn clean_ir_cache_refuses_symlinked_outputs_dir_without_touching_external_files() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let outside = dir.path().join("outside");
    let secret = outside.join("keep.txt");
    fs::create_dir_all(&plugin_dir).unwrap();
    fs::create_dir_all(&outside).unwrap();
    fs::write(&secret, b"external secret").unwrap();
    write_minimal_package(&pkg);

    let root = cache_root(&pkg);
    fs::create_dir_all(&root).unwrap();
    symlink(&outside, root.join("outputs")).unwrap();

    let clean = faber_cmd(&plugin_dir)
        .args(["clean", "--ir-cache"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(clean.status.code(), Some(65));
    assert_eq!(fs::read(&secret).unwrap(), b"external secret");
    assert!(
        fs::symlink_metadata(root.join("outputs"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[test]
fn clean_ir_cache_accepts_manifest_and_source_file_paths() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, None, "");
    write_minimal_package(&pkg);

    for (target_arg, out_name) in [
        (pkg.join("faber.toml"), "out1"),
        (pkg.join("src/main.fab"), "out2"),
    ] {
        let build = faber_cmd(&plugin_dir)
            .env(IR_CACHE_ENV, "1")
            .args(["build", "--target", "wasm", "--out-dir"])
            .arg(dir.path().join(out_name))
            .arg(&pkg)
            .output()
            .unwrap();
        assert!(build.status.success());
        assert!(cache_root(&pkg).join("heads/wasm-build.json").is_file());

        let clean = faber_cmd(&plugin_dir)
            .args(["clean", "--ir-cache"])
            .arg(&target_arg)
            .output()
            .unwrap();
        assert!(
            clean.status.success(),
            "clean with `{}` failed: {}",
            target_arg.display(),
            String::from_utf8_lossy(&clean.stderr)
        );
        assert!(!cache_root(&pkg).join("heads/wasm-build.json").exists());
        assert!(!cache_root(&pkg).join("outputs").exists());
    }
}

#[test]
fn opportunistic_gc_keeps_store_bounded_and_fails_open_on_readonly_root() {
    let dir = tempfile::tempdir().unwrap();
    let root = cache_root(dir.path());
    let store = GenerationStore::for_v2_route(&root, V2HeadRoute::wasm_build());
    let pkg = PackageInstanceId::new("gc_demo", "0.1.0", "root").unwrap();
    let profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    };

    let make_gen = |seed: u8| {
        let payload = vec![seed; 4096];
        let (digest, _) = store
            .publish_blob_bytes(&payload, PayloadEncoding::Text)
            .unwrap();
        let module = LogicalModuleId::new(pkg.clone(), "src/main.fab").unwrap();
        let record = ModuleArtifactRecord {
            module: module.clone(),
            display_name: Some("src/main.fab".to_owned()),
            tier: ArtifactTier::Hir,
            profile: profile.clone(),
            derivation_key: DerivationKey::parse("k", Sha256Hex::of_bytes(&[seed]).as_str())
                .unwrap(),
            payload_digest: digest,
            metadata_digest: None,
        };
        GenerationManifest::build(
            pkg.clone(),
            EntryMetadata {
                entry_module: Some(module),
                edition: "balbus".to_owned(),
                package_kind: Some("bin".to_owned()),
            },
            Sha256Hex::of_bytes(&[seed]),
            vec![record],
            Vec::new(),
        )
        .unwrap()
    };

    let v2 = V2Store::new(&root);
    let first = make_gen(1);
    store.commit_generation(&first).unwrap();
    let single_size = v2.measure_bytes_if_exists().unwrap();
    let budget = StorageBudget::new(single_size.saturating_mul(3), Duration::from_secs(60));

    // While a reader holds shared lifetime.lock, opportunistic GC defers cleanly without deleting.
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    assert_eq!(
        v2.collect_garbage(StorageBudget::new(1, Duration::ZERO))
            .unwrap(),
        radix::program::ir_cache::V2GcOutcome::DeferredContended
    );
    assert!(
        store
            .blobs()
            .has_verified(&first.artifacts[0].payload_digest)
            .unwrap()
    );
    drop(pinned);

    // Once idle, repeated opportunistic GC keeps total v2 bytes within budget.
    for seed in 2u8..=7u8 {
        let next = make_gen(seed);
        store.commit_generation(&next).unwrap();
        drop(maybe_collect_garbage(&store, budget, 0));
        let size = v2.measure_bytes_if_exists().unwrap();
        assert!(
            size <= budget.max_bytes,
            "seed {seed}: size {size} exceeded budget {}",
            budget.max_bytes
        );
    }

    // Read-only generations/ directory with a removable stale generation fails open (returns None
    // without error/panic) when GC tries to unlink the unreferenced manifest.
    let stale = make_gen(9);
    store.commit_generation(&stale).unwrap();
    let newer = make_gen(10);
    store.commit_generation(&newer).unwrap();
    let gens_dir = root.join("generations");
    let prev_mode = fs::metadata(&gens_dir).unwrap().permissions().mode();
    fs::set_permissions(&gens_dir, fs::Permissions::from_mode(0o555)).unwrap();
    let outcome = maybe_collect_garbage(&store, StorageBudget::new(1, Duration::ZERO), 0);
    fs::set_permissions(&gens_dir, fs::Permissions::from_mode(prev_mode)).unwrap();
    assert!(outcome.is_none());
}
