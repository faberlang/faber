//! End-to-end CLI tests for `faber cache <status|clean|gc|doctor>`, pin/lock protection,
//! bounded GC, and zero-write warm-hit verification (#614, #733).
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use radix::program::ir_cache::{
    ArtifactTier, COMMIT_LOCK_FILE_NAME, DerivationKey, EntryMetadata, GenerationManifest,
    GenerationStore, HirInitMode, LIFETIME_LOCK_FILE_NAME, LogicalModuleId, ModuleArtifactRecord,
    PackageInstanceId, PayloadEncoding, ProviderCarriageMode, STORE_RELATIVE_ROOT,
    STORE_V2_RELATIVE_ROOT, Sha256Hex, StorageBudget, TierPolicy, TierProfile, V2HeadRoute,
    V2LockContentionStatus, V2Store, maybe_collect_garbage,
};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";
const INTERNAL_MAX_BYTES_ENV: &str = "FABER_INTERNAL_TEST_IR_CACHE_MAX_BYTES";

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

fn write_testable_package(root: &Path) {
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"warm_demo\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    fs::write(
        src.join("helper.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn answer() → int {\n  return 42\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\nimport from \"./helper\" let helper\nimport from \"norma:console\" let console\nmain {\n  let int val ← helper.answer()\n  if val ≡ 42 {\n    console.print(\"ok\")\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("helper.proba"),
        "+++\nlocale = \"en\"\n+++\nimport from \"./helper\" let helper\ntest \"answer is 42\" {\n  assert helper.answer() ≡ 42\n}\n",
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
    cmd.env_remove(INTERNAL_MAX_BYTES_ENV);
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStat {
    len: u64,
    ino: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, FileStat> {
    let mut map = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).unwrap();
            let rel = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            if meta.file_type().is_dir() {
                stack.push(path);
            } else {
                map.insert(
                    rel,
                    FileStat {
                        len: meta.len(),
                        ino: meta.ino(),
                        mtime_sec: meta.mtime(),
                        mtime_nsec: meta.mtime_nsec(),
                    },
                );
            }
        }
    }
    map
}

struct ReadOnlyGuard {
    root: PathBuf,
    saved: Vec<(PathBuf, u32)>,
}

impl ReadOnlyGuard {
    fn lock_tree(root: &Path) -> Self {
        let mut dirs = Vec::new();
        let mut files = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(cur) = stack.pop() {
            let meta = fs::symlink_metadata(&cur).unwrap();
            dirs.push((cur.clone(), meta.permissions().mode()));
            for entry in fs::read_dir(&cur).unwrap().flatten() {
                let path = entry.path();
                let em = fs::symlink_metadata(&path).unwrap();
                if em.file_type().is_dir() {
                    stack.push(path);
                } else if em.file_type().is_file() {
                    files.push((path, em.permissions().mode()));
                }
            }
        }
        let mut saved = Vec::with_capacity(dirs.len() + files.len());
        for (path, mode) in &files {
            saved.push((path.clone(), *mode));
            fs::set_permissions(path, fs::Permissions::from_mode(0o444)).unwrap();
        }
        // Apply directory modes deepest-first so children stay accessible while changing.
        dirs.sort_by_key(|(p, _)| std::cmp::Reverse(p.components().count()));
        for (path, mode) in &dirs {
            saved.push((path.clone(), *mode));
            fs::set_permissions(path, fs::Permissions::from_mode(0o555)).unwrap();
        }
        Self {
            root: root.to_path_buf(),
            saved,
        }
    }
}

impl Drop for ReadOnlyGuard {
    fn drop(&mut self) {
        // Restore directories shallow-first before files.
        let mut dirs: Vec<_> = self
            .saved
            .iter()
            .filter(|(p, _)| p == &self.root || p.is_dir())
            .cloned()
            .collect();
        dirs.sort_by_key(|(p, _)| p.components().count());
        for (path, mode) in dirs {
            drop(fs::set_permissions(&path, fs::Permissions::from_mode(mode)));
        }
        for (path, mode) in &self.saved {
            drop(fs::set_permissions(path, fs::Permissions::from_mode(*mode)));
        }
    }
}

#[test]
fn cache_cli_replaces_clean_and_absent_store_stays_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, None, "");
    write_minimal_package(&pkg);

    // Retired `faber clean --ir-cache` is no longer a top-level command.
    let old_clean = faber_cmd(&plugin_dir)
        .args(["clean", "--ir-cache"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!old_clean.status.success());

    // Default build with FABER_IR_CACHE unset remains opt-in and creates no cache store.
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

    // status, doctor, gc, and clean all succeed on absent store without creating directories.
    for sub in ["status", "doctor", "gc", "clean"] {
        let out = faber_cmd(&plugin_dir)
            .args(["cache", sub, "--json"])
            .arg(&pkg)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "cache {sub} on absent store failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert!(
            !cache_root(&pkg).exists(),
            "cache {sub} must not create v2 store on absent package"
        );
    }
}

#[test]
fn cache_clean_removes_all_disposable_v2_and_legacy_v1_without_touching_sources_or_symlinks() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let out_dir = dir.path().join("out");
    let launch_log = dir.path().join("launches.log");
    let outside = dir.path().join("outside-keep.txt");
    fs::create_dir_all(&plugin_dir).unwrap();
    fs::write(&outside, b"must survive clean").unwrap();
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

    // Plant fresh tmp file, unexpected disposable regular file, symlink, and a legacy v1 file.
    let fresh_tmp = root.join("tmp/fresh.tmp");
    fs::create_dir_all(fresh_tmp.parent().unwrap()).unwrap();
    fs::write(&fresh_tmp, b"fresh-tmp").unwrap();
    let unexpected = root.join("unexpected-junk.bin");
    fs::write(&unexpected, b"disposable-unexpected").unwrap();
    let sym = root.join("outputs/index/external-link.json");
    symlink(&outside, &sym).unwrap();
    let v1_root = pkg.join(STORE_RELATIVE_ROOT);
    fs::create_dir_all(v1_root.join("generations")).unwrap();
    fs::write(v1_root.join("head.json"), b"{}").unwrap();

    // Run `faber cache status --json` and verify breakdown includes budget and legacy v1.
    let status_out = faber_cmd(&plugin_dir)
        .args(["cache", "status", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(status_out.status.success());
    let status: serde_json::Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status["exists"], true);
    assert_eq!(
        status["budget_max_bytes"],
        StorageBudget::default().max_bytes
    );
    assert_eq!(status["locks"]["lifetime"], "available");
    assert_eq!(status["locks"]["commit"], "available");
    assert_eq!(status["legacy_v1"]["exists"], true);
    assert!(status["other_bytes"].as_u64().unwrap() >= 21);

    // Run `faber cache clean --json <pkg>`.
    let clean = faber_cmd(&plugin_dir)
        .args(["cache", "clean", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        clean.status.success(),
        "clean failed: {}",
        String::from_utf8_lossy(&clean.stderr)
    );
    let clean_json: serde_json::Value = serde_json::from_slice(&clean.stdout).unwrap();
    assert_eq!(clean_json["status"], "cleaned");
    assert_eq!(clean_json["bytes_after"], 0);

    // All disposable v2 contents + unexpected regular files are removed; locks and symlink stay.
    assert!(!root.join("heads/wasm-build.json").exists());
    assert_eq!(count_files_with_ext(&root.join("generations"), "json"), 0);
    assert_eq!(count_files_with_ext(&root.join("blobs"), "blob"), 0);
    assert!(!fresh_tmp.exists());
    assert!(!unexpected.exists());
    assert!(fs::symlink_metadata(&sym).unwrap().file_type().is_symlink());
    assert_eq!(fs::read(&outside).unwrap(), b"must survive clean");
    assert!(root.join(LIFETIME_LOCK_FILE_NAME).is_file());
    assert!(root.join(COMMIT_LOCK_FILE_NAME).is_file());
    assert_eq!(V2Store::new(&root).measure_bytes_if_exists().unwrap(), 0);
    assert!(!v1_root.join("head.json").exists());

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
fn cache_clean_reports_busy_nonzero_when_reader_holds_lock_then_reclaims_after_release() {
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
    // key misses while L2 IR exact-hit matches and holds an active shared lifetime lock).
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

    // `cache status` reports contended accurately without fake reader counts.
    let status_out = faber_cmd(&plugin_dir)
        .args(["cache", "status", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(status_out.status.success());
    let status_json: serde_json::Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status_json["locks"]["lifetime"], "contended");

    // `cache gc` defers cleanly while contended.
    let gc_during = faber_cmd(&plugin_dir)
        .args(["cache", "gc", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(gc_during.status.success());
    let gc_json: serde_json::Value = serde_json::from_slice(&gc_during.stdout).unwrap();
    assert_eq!(gc_json["status"], "deferred_contended");

    // `cache clean` reports busy with nonzero exit and preserves all live data.
    let during = faber_cmd(&plugin_dir)
        .args(["cache", "clean", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(during.status.code(), Some(1));
    let during_json: serde_json::Value = serde_json::from_slice(&during.stdout).unwrap();
    assert_eq!(during_json["status"], "busy");
    assert_eq!(during_json["v2_busy"], true);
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
        .args(["cache", "clean", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        after.status.success(),
        "clean after release failed: {}",
        String::from_utf8_lossy(&after.stderr)
    );
    let after_json: serde_json::Value = serde_json::from_slice(&after.stdout).unwrap();
    assert_eq!(after_json["status"], "cleaned");
    assert_eq!(after_json["bytes_after"], 0);
    assert!(!root.join("heads/wasm-build.json").exists());
    assert!(!root.join("outputs").exists());
    assert_eq!(v2_store.measure_bytes_if_exists().unwrap(), 0);
}

#[test]
fn cache_clean_refuses_symlinked_outputs_dir_without_touching_external_files() {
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
        .args(["cache", "clean"])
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
fn cache_doctor_validates_healthy_and_detects_corrupt_store() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, None, "");
    write_minimal_package(&pkg);

    let build = faber_cmd(&plugin_dir)
        .env(IR_CACHE_ENV, "1")
        .args(["build", "--target", "wasm", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(build.status.success());

    // Healthy populated store passes doctor cleanly with exit 0.
    let ok_doc = faber_cmd(&plugin_dir)
        .args(["cache", "doctor", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        ok_doc.status.success(),
        "doctor failed on healthy store: {}",
        String::from_utf8_lossy(&ok_doc.stdout)
    );
    let ok_json: serde_json::Value = serde_json::from_slice(&ok_doc.stdout).unwrap();
    assert_eq!(ok_json["healthy"], true);
    assert_eq!(ok_json["error_count"], 0);
    assert!(ok_json["checked_heads"].as_u64().unwrap() >= 1);
    assert!(ok_json["checked_output_indexes"].as_u64().unwrap() >= 1);

    // Corrupt an output index JSON file and ensure doctor exits nonzero with an error finding.
    let idx_dir = cache_root(&pkg).join("outputs/index");
    let idx_file = fs::read_dir(&idx_dir)
        .unwrap()
        .flatten()
        .next()
        .unwrap()
        .path();
    fs::write(&idx_file, b"{corrupt-json").unwrap();

    let bad_doc = faber_cmd(&plugin_dir)
        .args(["cache", "doctor", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(bad_doc.status.code(), Some(1));
    let bad_json: serde_json::Value = serde_json::from_slice(&bad_doc.stdout).unwrap();
    assert_eq!(bad_json["healthy"], false);
    assert!(bad_json["error_count"].as_u64().unwrap() >= 1);
}

#[test]
fn cache_clean_accepts_manifest_and_source_file_paths() {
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
            .args(["cache", "clean"])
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
fn warm_hit_routes_perform_zero_cache_writes_even_on_read_only_v2_store() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    let launch_log = dir.path().join("launches.log");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir, Some(&launch_log), "");
    write_testable_package(&pkg);

    let out_cold = dir.path().join("out-cold");
    let out_warm = dir.path().join("out-warm");
    let out_ro = dir.path().join("out-ro");

    // Seed warm heads for build -t wasm, check, test, and run.
    let pkg_str = pkg.to_str().unwrap();
    for args in [
        vec![
            "build",
            "--target",
            "wasm",
            "--out-dir",
            out_cold.to_str().unwrap(),
            pkg_str,
        ],
        vec!["check", pkg_str],
        vec!["test", pkg_str],
        vec!["run", pkg_str],
    ] {
        let res = faber_cmd(&plugin_dir)
            .env(IR_CACHE_ENV, "1")
            .args(&args)
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "seed {:?} failed: {}",
            args,
            String::from_utf8_lossy(&res.stderr)
        );
    }
    assert_eq!(read_launch_count(&launch_log), 1);

    let root = cache_root(&pkg);
    let before_writable = snapshot_tree(&root);

    // 1. Writable warm hits must leave every (len, ino, mtime_ns) in target/faber/ir/v2 unchanged.
    for (label, args, check_plugin_zero) in [
        (
            "build-wasm",
            vec![
                "build",
                "--target",
                "wasm",
                "--out-dir",
                out_warm.to_str().unwrap(),
                pkg_str,
            ],
            true,
        ),
        ("check", vec!["check", pkg_str], false),
        ("test", vec!["test", pkg_str], false),
        ("run", vec!["run", pkg_str], false),
    ] {
        let counts_path = dir.path().join(format!("counts-writable-{label}.json"));
        let res = faber_cmd(&plugin_dir)
            .env(IR_CACHE_ENV, "1")
            .env(PHASE_COUNTS_ENV, &counts_path)
            .args(&args)
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "writable warm {label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let counts: serde_json::Value =
            serde_json::from_slice(&fs::read(&counts_path).unwrap()).unwrap();
        assert_eq!(
            counts["ir_cache"]["exact_hits"], 1,
            "{label} expected exact_hit: {counts}"
        );
        if check_plugin_zero {
            assert_eq!(counts["plugin"]["launches"], 0, "{label}: {counts}");
        }
    }
    assert_eq!(read_launch_count(&launch_log), 1);
    assert_eq!(
        snapshot_tree(&root),
        before_writable,
        "writable warm hits mutated target/faber/ir/v2"
    );

    // 2. Kernel-enforced read-only proof: chmod 0555 dirs / 0444 files across target/faber/ir/v2/.
    let _ro_guard = ReadOnlyGuard::lock_tree(&root);
    for (label, args, check_plugin_zero) in [
        (
            "build-wasm",
            vec![
                "build",
                "--target",
                "wasm",
                "--out-dir",
                out_ro.to_str().unwrap(),
                pkg_str,
            ],
            true,
        ),
        ("check", vec!["check", pkg_str], false),
        ("test", vec!["test", pkg_str], false),
        ("run", vec!["run", pkg_str], false),
    ] {
        let counts_path = dir.path().join(format!("counts-ro-{label}.json"));
        let res = faber_cmd(&plugin_dir)
            .env(IR_CACHE_ENV, "1")
            .env(PHASE_COUNTS_ENV, &counts_path)
            .args(&args)
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "read-only warm {label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let counts: serde_json::Value =
            serde_json::from_slice(&fs::read(&counts_path).unwrap()).unwrap();
        assert_eq!(
            counts["ir_cache"]["exact_hits"], 1,
            "ro {label} expected exact_hit: {counts}"
        );
        assert_eq!(
            counts["ir_cache"]["exact_misses"], 0,
            "ro {label} unexpected miss: {counts}"
        );
        assert_eq!(
            counts["ir_cache"]["blobs_written"], 0,
            "ro {label} wrote blobs: {counts}"
        );
        assert_eq!(
            counts["ir_cache"]["generations_published"], 0,
            "ro {label} published generations: {counts}"
        );
        assert_eq!(
            counts["ir_cache"]["frontend_skip_fallbacks"], 0,
            "ro {label} fell back: {counts}"
        );
        assert!(
            counts["ir_cache"]["last_miss_reason"].is_null(),
            "ro {label} had miss reason: {counts}"
        );
        if check_plugin_zero {
            assert_eq!(counts["plugin"]["launches"], 0, "ro {label}: {counts}");
        }
    }
    assert_eq!(read_launch_count(&launch_log), 1);
    assert_eq!(snapshot_tree(&root), before_writable);
}

#[test]
fn cache_gc_cli_evicts_unreferenced_generations_and_reports_savings() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_minimal_package(&pkg);

    let root = cache_root(&pkg);
    let store = V2Store::new(&root);
    let pkg_id = PackageInstanceId::new("gc_cli_demo", "0.1.0", "root").unwrap();
    let profile = TierProfile {
        schema_version: 1,
        provider_carriage: ProviderCarriageMode::IncludeCarried,
        policy: TierPolicy::Hir {
            host_float_widen: false,
            init_mode: HirInitMode::Eager,
        },
    };
    for seed in 1u8..=3u8 {
        let payload = vec![seed; 4096];
        let (digest, _) = store
            .publish_blob_bytes(&payload, PayloadEncoding::Text)
            .unwrap();
        let module = LogicalModuleId::new(pkg_id.clone(), "src/main.fab").unwrap();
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
        let manifest = GenerationManifest::build(
            pkg_id.clone(),
            EntryMetadata {
                entry_module: Some(module),
                edition: "balbus".to_owned(),
                package_kind: Some("bin".to_owned()),
            },
            Sha256Hex::of_bytes(&[seed]),
            vec![record],
            Vec::new(),
        )
        .unwrap();
        store
            .commit_generation_for(&V2HeadRoute::wasm_build(), &manifest)
            .unwrap();
    }

    let before = store.measure_bytes_if_exists().unwrap();
    let gc = faber_cmd(&plugin_dir)
        .env(INTERNAL_MAX_BYTES_ENV, "1")
        .args(["cache", "gc", "--json"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        gc.status.success(),
        "cache gc failed: {}",
        String::from_utf8_lossy(&gc.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&gc.stdout).unwrap();
    assert_eq!(json["status"], "completed");
    assert_eq!(json["bytes_before"].as_u64().unwrap(), before);
    assert!(json["bytes_after"].as_u64().unwrap() < before);
    assert!(json["generations_removed"].as_u64().unwrap() >= 2);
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
