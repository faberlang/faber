//! End-to-end CLI verification that `--no-ir-cache` enforces complete bypass across every route
//! even when `FABER_IR_CACHE=1` is set (#722).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, SystemTime};

const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";
const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const FRAG_DIR_ENV: &str = "FABER_WASM_FRAGMENT_CACHE_DIR";
const FRAG_STATS_ENV: &str = "FABER_WASM_FRAGMENT_STATS_FILE";
const STORE_REL: &str = "target/faber/ir/v2";

#[derive(Debug, Clone, PartialEq, Eq)]
struct EntryMeta {
    is_dir: bool,
    len: u64,
    mtime: Option<SystemTime>,
    sha256: Option<String>,
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, EntryMeta> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, EntryMeta>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            let rel = path.strip_prefix(base).unwrap_or(&path).to_path_buf();
            if meta.is_dir() {
                out.insert(
                    rel,
                    EntryMeta {
                        is_dir: true,
                        len: 0,
                        mtime: meta.modified().ok(),
                        sha256: None,
                    },
                );
                walk(base, &path, out);
            } else {
                let bytes = fs::read(&path).expect("read store file");
                let digest = handroll::sha256(&bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                out.insert(
                    rel,
                    EntryMeta {
                        is_dir: false,
                        len: meta.len(),
                        mtime: meta.modified().ok(),
                        sha256: Some(digest),
                    },
                );
            }
        }
    }
    let mut out = BTreeMap::new();
    if root.exists() {
        walk(root, root, &mut out);
    }
    out
}

fn find_blob_files(root: &Path) -> Vec<PathBuf> {
    let mut blobs: Vec<PathBuf> = snapshot_tree(root)
        .into_iter()
        .filter(|(rel, meta)| {
            !meta.is_dir && rel.components().any(|comp| comp.as_os_str() == "blobs")
        })
        .map(|(rel, _)| root.join(rel))
        .collect();
    blobs.sort();
    blobs
}

fn corrupt_one_blob(store_root: &Path) -> PathBuf {
    let blobs = find_blob_files(store_root);
    let target = blobs
        .first()
        .unwrap_or_else(|| panic!("expected at least one blob under {}", store_root.display()))
        .clone();
    let mut bytes = fs::read(&target).expect("read blob to corrupt");
    if let Some(first) = bytes.first_mut() {
        *first ^= 0xff;
    } else {
        bytes.push(0xaa);
    }
    fs::write(&target, &bytes).expect("write corrupted blob");
    target
}

fn pause_for_mtime_granularity() {
    // Allow coarse filesystem mtime clocks to distinguish accidental writes or repairs.
    std::thread::sleep(Duration::from_millis(20));
}

fn assert_zero_cache_activity(counts: &serde_json::Value, label: &str) {
    let cache = &counts["ir_cache"];
    assert_eq!(cache["exact_hits"], 0, "{label}: {counts}");
    assert_eq!(cache["transport_modules_reused"], 0, "{label}: {counts}");
    assert_eq!(cache["frontend_skip_fallbacks"], 0, "{label}: {counts}");
    assert_eq!(cache["generations_published"], 0, "{label}: {counts}");
    assert_eq!(cache["blobs_written"], 0, "{label}: {counts}");
    assert_eq!(cache["blobs_deduped"], 0, "{label}: {counts}");
    assert_eq!(cache["blobs_replaced_corrupt"], 0, "{label}: {counts}");
    assert_eq!(cache["last_miss_reason"], "bypassed", "{label}: {counts}");
}

fn assert_store_untouched(
    before: &BTreeMap<PathBuf, EntryMeta>,
    after: &BTreeMap<PathBuf, EntryMeta>,
    label: &str,
) {
    assert_eq!(
        before, after,
        "{label}: cache store mutated under --no-ir-cache"
    );
    for rel in after.keys() {
        let is_lock_or_pin = rel.extension().and_then(|ext| ext.to_str()) == Some("lock")
            || (rel.components().any(|comp| comp.as_os_str() == "pins")
                && rel.file_name().is_some_and(|name| name != "pins"));
        assert!(
            !is_lock_or_pin || before.contains_key(rel),
            "{label}: unexpected new lock/pin artifact in store: {}",
            rel.display()
        );
    }
}

fn run_faber(
    cwd: Option<&Path>,
    args: &[&str],
    extra_env: &[(&str, &str)],
    counts_path: Option<&Path>,
) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.args(args)
        .stdin(Stdio::null())
        .env_remove(IR_CACHE_ENV)
        .env_remove(IR_CACHE_BYPASS_ENV)
        .env_remove(PHASE_COUNTS_ENV)
        .env_remove(FRAG_DIR_ENV)
        .env_remove(FRAG_STATS_ENV);
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    if let Some(path) = counts_path {
        cmd.env(PHASE_COUNTS_ENV, path);
    }
    cmd.output().expect("spawn faber binary")
}

fn read_counts(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&fs::read(path).expect("read phase counts")).expect("parse phase counts")
}

fn write_test_package(root: &Path) {
    let src = root.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"bypass_test\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [library]\nprovider = \"bypass_test\"\n\n\
         [paths]\nsource = \"src\"\n\n\
         [build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .expect("write test manifest");
    fs::write(
        src.join("lib.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → int {\n  return 40\n}\n",
    )
    .expect("write lib.fab");
    fs::write(
        src.join("math.proba"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./lib\" let lib\n\ntest \"sum_matches\" {\n  assert lib.base() + 2 ≡ 42\n}\n",
    )
    .expect("write math.proba");
}

#[cfg(all(feature = "mir-clif", feature = "prebuilt-clif-runtime"))]
#[test]
fn clif_build_no_ir_cache_ignores_opt_in_and_preseeded_store() {
    let work = tempfile::tempdir().expect("tempdir");
    let pkg = work.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"cached_wasm\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write wasm manifest");
    fs::write(
        src.join("helper.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn answer() → int {\n  return 42\n}\n",
    )
    .expect("write wasm helper.fab");
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./helper\" let helper\n\nmain {\n  let int ? ← helper.answer()\n}\n",
    )
    .expect("write wasm main.fab");
    let store = pkg.join(STORE_REL);

    // 1. Fresh package with FABER_IR_CACHE=1 --no-ir-cache creates no store.
    let out_fresh = work.path().join("out_fresh");
    let fresh = run_faber(
        Some(&pkg),
        &[
            "build",
            "--target",
            "clif",
            "--no-ir-cache",
            "-o",
            out_fresh.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        fresh.status.success(),
        "clif fresh bypass failed: {}",
        String::from_utf8_lossy(&fresh.stderr)
    );
    assert!(
        !store.exists(),
        "fresh --no-ir-cache must not create {}",
        store.display()
    );

    // 2. Seed store with FABER_IR_CACHE=1.
    let out_seed = work.path().join("out_seed");
    let seed = run_faber(
        Some(&pkg),
        &[
            "build",
            "--target",
            "clif",
            "-o",
            out_seed.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        seed.status.success(),
        "clif seed failed: {}",
        String::from_utf8_lossy(&seed.stderr)
    );
    assert!(
        store.exists(),
        "FABER_IR_CACHE=1 must seed {}",
        store.display()
    );
    corrupt_one_blob(&store);
    let before = snapshot_tree(&store);
    pause_for_mtime_granularity();

    // 3. Pre-seeded store with FABER_IR_CACHE=1 --no-ir-cache leaves store untouched.
    let out_bypass = work.path().join("out_bypass");
    let bypass = run_faber(
        Some(&pkg),
        &[
            "build",
            "--target",
            "clif",
            "--no-ir-cache",
            "-o",
            out_bypass.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        bypass.status.success(),
        "clif preseeded bypass failed: {}",
        String::from_utf8_lossy(&bypass.stderr)
    );
    let after = snapshot_tree(&store);
    assert_store_untouched(&before, &after, "build -t clif");
}

#[cfg(all(feature = "run", feature = "device"))]
#[test]
fn kir_emit_no_ir_cache_ignores_opt_in_and_preseeded_store() {
    let work = tempfile::tempdir().expect("tempdir");
    let pkg = work.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"kir_bypass\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write kir manifest");
    fs::write(
        src.join("helpers.fab"),
        "@ public\nfn shared_scale(f32 hi) → f32 ∴ (hi * hi) / hi\n",
    )
    .expect("write helpers.fab");
    fs::write(
        src.join("main.fab"),
        concat!(
            "+++ toml\n",
            "locale = \"en\"\n",
            "+++ faber\n\n",
            "import from \"./helpers\" let helpers\n\n",
            "@ public\n",
            "kernel fill<size N>(mut tensor<f32, [N]> out) → void {\n",
            "    for from out at [i] thread lane let old {\n",
            "        out[[i]] ← ((i + 1) ↦ f32)\n",
            "    }\n",
            "}\n\n",
            "main {\n",
            "    let f32 hi ← 1.0e20\n",
            "    let f32 ? ← helpers.shared_scale(hi)\n",
            "    let size N ← 4\n",
            "    mut tensor<f32, [size N]> out ← tf32[size N] {}\n",
            "    fill(mut out)\n",
            "    let f32 ? ← out[[0]]\n",
            "}\n",
        ),
    )
    .expect("write main.fab");
    let store = pkg.join(STORE_REL);

    // 1. Fresh package creates no store.
    let fresh = run_faber(
        Some(&pkg),
        &[
            "emit",
            "-t",
            "kir",
            "--kir-target",
            "metal",
            "--no-ir-cache",
            pkg.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        fresh.status.success(),
        "kir fresh bypass failed: {}",
        String::from_utf8_lossy(&fresh.stderr)
    );
    assert!(
        !store.exists(),
        "fresh kir --no-ir-cache must not create {}",
        store.display()
    );

    // 2. Seed store.
    let seed = run_faber(
        Some(&pkg),
        &[
            "emit",
            "-t",
            "kir",
            "--kir-target",
            "metal",
            pkg.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        seed.status.success(),
        "kir seed failed: {}",
        String::from_utf8_lossy(&seed.stderr)
    );
    assert!(
        store.exists(),
        "FABER_IR_CACHE=1 must seed {}",
        store.display()
    );
    corrupt_one_blob(&store);
    let before = snapshot_tree(&store);
    pause_for_mtime_granularity();

    // 3. Pre-seeded store with --no-ir-cache matches fresh output and leaves store untouched.
    let bypass = run_faber(
        Some(&pkg),
        &[
            "emit",
            "-t",
            "kir",
            "--kir-target",
            "metal",
            "--no-ir-cache",
            pkg.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        bypass.status.success(),
        "kir preseeded bypass failed: {}",
        String::from_utf8_lossy(&bypass.stderr)
    );
    assert_eq!(
        bypass.stdout, fresh.stdout,
        "kir bypass must match fresh output"
    );
    let after = snapshot_tree(&store);
    assert_store_untouched(&before, &after, "emit -t kir");
}

#[cfg(feature = "device")]
#[test]
fn air_emit_no_ir_cache_ignores_opt_in_and_preseeded_store() {
    let work = tempfile::tempdir().expect("tempdir");
    let pkg = work.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"air_bypass\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"kernel.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    let entry = src.join("kernel.fab");
    fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ faber { lane = \"air\" }\nfn add_sum(tf32[2] x) → f32 {\n    return (x + x).sum()\n}\n",
    )
    .expect("write air entry");
    let store = pkg.join(STORE_REL);
    let entry_str = entry.to_str().unwrap();

    // 1. Fresh standalone AIR and plain AIR with --no-ir-cache create no store.
    for (label, args) in [
        (
            "emit -t air (fresh)",
            vec!["emit", "-t", "air", "--no-ir-cache", entry_str],
        ),
        (
            "emit -t air --internal-standalone-air (fresh)",
            vec![
                "emit",
                "-t",
                "air",
                "--internal-standalone-air",
                "--no-ir-cache",
                entry_str,
            ],
        ),
    ] {
        let counts_path = work
            .path()
            .join(format!("{label}.json").replace([' ', '/'], "_"));
        let out = run_faber(
            Some(&pkg),
            &args,
            &[(IR_CACHE_ENV, "1")],
            Some(&counts_path),
        );
        assert!(
            out.status.success(),
            "{label} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !store.exists(),
            "{label} must not create {}",
            store.display()
        );
        assert_zero_cache_activity(&read_counts(&counts_path), label);
    }

    // 2. Seed standalone AIR cache.
    let seed = run_faber(
        Some(&pkg),
        &["emit", "-t", "air", "--internal-standalone-air", entry_str],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        seed.status.success(),
        "air seed failed: {}",
        String::from_utf8_lossy(&seed.stderr)
    );
    assert!(
        store.exists(),
        "FABER_IR_CACHE=1 must seed {}",
        store.display()
    );
    corrupt_one_blob(&store);
    let before = snapshot_tree(&store);
    pause_for_mtime_granularity();

    // 3. Pre-seeded store with --no-ir-cache produces zero cache activity and leaves store untouched.
    let counts_path = work.path().join("air_preseeded.json");
    let bypass = run_faber(
        Some(&pkg),
        &[
            "emit",
            "-t",
            "air",
            "--internal-standalone-air",
            "--no-ir-cache",
            entry_str,
        ],
        &[(IR_CACHE_ENV, "1")],
        Some(&counts_path),
    );
    assert!(
        bypass.status.success(),
        "air preseeded bypass failed: {}",
        String::from_utf8_lossy(&bypass.stderr)
    );
    assert_zero_cache_activity(&read_counts(&counts_path), "emit -t air (preseeded)");
    let after = snapshot_tree(&store);
    assert_store_untouched(&before, &after, "emit -t air");
}

#[cfg(feature = "lir")]
#[test]
fn lir_emit_no_ir_cache_ignores_opt_in_and_preseeded_store() {
    let work = tempfile::tempdir().expect("tempdir");
    let pkg = work.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"lir_bypass\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"la\"\n",
    )
    .expect("write manifest");
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio saluta() {}\n",
    )
    .expect("write lir entry");
    let store = pkg.join(STORE_REL);
    let entry_str = entry.to_str().unwrap();

    // 1. Fresh package creates no store.
    let fresh = run_faber(
        Some(&pkg),
        &["emit", "-t", "lir", "--no-ir-cache", entry_str],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        fresh.status.success(),
        "lir fresh bypass failed: {}",
        String::from_utf8_lossy(&fresh.stderr)
    );
    assert!(
        !store.exists(),
        "fresh lir --no-ir-cache must not create {}",
        store.display()
    );

    // 2. Seed store.
    let seed = run_faber(
        Some(&pkg),
        &["emit", "-t", "lir", entry_str],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        seed.status.success(),
        "lir seed failed: {}",
        String::from_utf8_lossy(&seed.stderr)
    );
    assert!(
        store.exists(),
        "FABER_IR_CACHE=1 must seed {}",
        store.display()
    );
    corrupt_one_blob(&store);
    let before = snapshot_tree(&store);
    pause_for_mtime_granularity();

    // 3. Pre-seeded store with --no-ir-cache matches fresh output and leaves store untouched.
    let bypass = run_faber(
        Some(&pkg),
        &["emit", "-t", "lir", "--no-ir-cache", entry_str],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        bypass.status.success(),
        "lir preseeded bypass failed: {}",
        String::from_utf8_lossy(&bypass.stderr)
    );
    assert_eq!(
        bypass.stdout, fresh.stdout,
        "lir bypass must match fresh output"
    );
    let after = snapshot_tree(&store);
    assert_store_untouched(&before, &after, "emit -t lir");
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
#[test]
fn check_test_run_no_ir_cache_ignore_opt_in_and_preseeded_store() {
    let work = tempfile::tempdir().expect("tempdir");
    let pkg = work.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"cached_wasm\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write wasm manifest");
    fs::write(
        src.join("helper.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn answer() → int {\n  return 42\n}\n",
    )
    .expect("write wasm helper.fab");
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./helper\" let helper\n\nmain {\n  let int ? ← helper.answer()\n}\n",
    )
    .expect("write wasm main.fab");
    let store = pkg.join(STORE_REL);
    let pkg_str = pkg.to_str().unwrap();

    let test_pkg = work.path().join("test_pkg");
    write_test_package(&test_pkg);
    let test_store = test_pkg.join(STORE_REL);
    let test_pkg_str = test_pkg.to_str().unwrap();

    for (name, cwd, pkg_store, args) in [
        (
            "check",
            &pkg,
            &store,
            vec!["check", "--no-ir-cache", pkg_str],
        ),
        (
            "test",
            &test_pkg,
            &test_store,
            vec!["test", "--no-ir-cache", test_pkg_str],
        ),
        ("run", &pkg, &store, vec!["run", "--no-ir-cache", pkg_str]),
    ] {
        // Fresh package: zero store created, zero cache activity.
        let fresh_counts = work.path().join(format!("{name}_fresh.json"));
        let fresh = run_faber(
            Some(cwd),
            &args,
            &[(IR_CACHE_ENV, "1")],
            Some(&fresh_counts),
        );
        assert!(
            fresh.status.success(),
            "{name} fresh bypass failed: {}",
            String::from_utf8_lossy(&fresh.stderr)
        );
        assert!(
            !pkg_store.exists(),
            "{name} fresh --no-ir-cache created {}",
            pkg_store.display()
        );
        assert_zero_cache_activity(&read_counts(&fresh_counts), &format!("{name} (fresh)"));
    }

    // Seed check/run and test subtrees with FABER_IR_CACHE=1.
    for (cwd, seed_args) in [
        (&pkg, vec!["check", pkg_str]),
        (&test_pkg, vec!["test", test_pkg_str]),
        (&pkg, vec!["run", pkg_str]),
    ] {
        let out = run_faber(Some(cwd), &seed_args, &[(IR_CACHE_ENV, "1")], None);
        assert!(
            out.status.success(),
            "seed {:?} failed: {}",
            seed_args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert!(
        store.join("heads/check.json").is_file(),
        "check cache must be seeded"
    );
    assert!(
        store.join("heads/run.json").is_file(),
        "run cache must be seeded"
    );
    assert!(
        test_store.join("heads/test.json").is_file(),
        "test cache must be seeded"
    );
    assert!(!store.join("check").exists(), "no nested check/ store");
    assert!(!test_store.join("test").exists(), "no nested test/ store");
    corrupt_one_blob(&store);
    corrupt_one_blob(&test_store);
    let before_pkg = snapshot_tree(&store);
    let before_test = snapshot_tree(&test_store);
    pause_for_mtime_granularity();

    for (name, cwd, args) in [
        ("check", &pkg, vec!["check", "--no-ir-cache", pkg_str]),
        (
            "test",
            &test_pkg,
            vec!["test", "--no-ir-cache", test_pkg_str],
        ),
        ("run", &pkg, vec!["run", "--no-ir-cache", pkg_str]),
    ] {
        let counts_path = work.path().join(format!("{name}_preseeded.json"));
        let out = run_faber(Some(cwd), &args, &[(IR_CACHE_ENV, "1")], Some(&counts_path));
        assert!(
            out.status.success(),
            "{name} preseeded bypass failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_zero_cache_activity(&read_counts(&counts_path), &format!("{name} (preseeded)"));
    }
    assert_store_untouched(&before_pkg, &snapshot_tree(&store), "check/run");
    assert_store_untouched(&before_test, &snapshot_tree(&test_store), "test");
}

#[cfg(unix)]
#[test]
fn wasm_build_and_emit_no_ir_cache_block_store_and_child_fragment_env() {
    use std::os::unix::fs::PermissionsExt;

    let work = tempfile::tempdir().expect("tempdir");
    let pkg = work.path().join("pkg");
    let src = pkg.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"cached_wasm\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write wasm manifest");
    fs::write(
        src.join("helper.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn answer() → int {\n  return 42\n}\n",
    )
    .expect("write wasm helper.fab");
    fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./helper\" let helper\n\nmain {\n  let int ? ← helper.answer()\n}\n",
    )
    .expect("write wasm main.fab");
    let store = pkg.join(STORE_REL);
    let bin_dir = work.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("create bin dir");
    let child_env_log = work.path().join("child_env.log");
    let schema = radix_hir_fhir::SCHEMA_VERSION;
    let mock = bin_dir.join("faber-emit-wasm");
    fs::write(
        &mock,
        format!(
            r#"#!/bin/sh
if [ "$1" = "capabilities" ]; then
  printf '{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":true,"package_module_digests":true,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{schema}}}]}}'
  exit 0
fi
printf 'verb=%s ir=%s bypass=%s frag=%s stats=%s\n' "$1" "${{FABER_IR_CACHE:-<unset>}}" "${{FABER_IR_CACHE_BYPASS:-<unset>}}" "${{FABER_WASM_FRAGMENT_CACHE_DIR:-<unset>}}" "${{FABER_WASM_FRAGMENT_STATS_FILE:-<unset>}}" >> "{log}"
printf '\0asm\x01\x00\x00\x00'
"#,
            log = child_env_log.display()
        ),
    )
    .expect("write mock wasm emitter");
    fs::set_permissions(&mock, fs::Permissions::from_mode(0o755)).expect("chmod mock emitter");

    let fake_home = work.path().join("home");
    fs::create_dir_all(&fake_home).expect("create fake home");
    let fake_home_str = fake_home.to_str().unwrap();
    let path_env = match std::env::var_os("PATH") {
        Some(existing) => format!("{}:{}", bin_dir.display(), existing.to_string_lossy()),
        None => bin_dir.display().to_string(),
    };
    let inherited_frag = work.path().join("inherited_frags");
    let inherited_stats = work.path().join("inherited_stats.json");
    let pkg_str = pkg.to_str().unwrap();

    // 1. Fresh build -t wasm and emit -t wasm with --no-ir-cache strip child cache env and create no store.
    for (name, args) in [
        (
            "build -t wasm (fresh)",
            vec![
                "build",
                "-t",
                "wasm",
                "--no-ir-cache",
                "-o",
                work.path().join("fresh_build").to_str().unwrap(),
                pkg_str,
            ],
        ),
        (
            "emit -t wasm (fresh)",
            vec![
                "emit",
                "-t",
                "wasm",
                "--no-ir-cache",
                "-o",
                work.path().join("fresh_emit.wasm").to_str().unwrap(),
                pkg_str,
            ],
        ),
    ] {
        let counts_path = work.path().join(format!("{name}.json").replace(' ', "_"));
        let out = run_faber(
            Some(&pkg),
            &args,
            &[
                ("HOME", fake_home_str),
                ("PATH", &path_env),
                (IR_CACHE_ENV, "1"),
                (FRAG_DIR_ENV, inherited_frag.to_str().unwrap()),
                (FRAG_STATS_ENV, inherited_stats.to_str().unwrap()),
            ],
            Some(&counts_path),
        );
        assert!(
            out.status.success(),
            "{name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !store.exists(),
            "{name} must not create {}",
            store.display()
        );
        assert!(
            !inherited_frag.exists(),
            "{name} must not create fragment dir"
        );
        assert!(
            !inherited_stats.exists(),
            "{name} must not create fragment stats file"
        );
        let counts = read_counts(&counts_path);
        assert_eq!(counts["plugin"]["launches"], 1, "{name}: {counts}");
        assert_zero_cache_activity(&counts, name);
    }
    let fresh_log = fs::read_to_string(&child_env_log).expect("read child env log");
    assert_eq!(fresh_log.lines().count(), 2, "{fresh_log}");
    for line in fresh_log.lines() {
        assert!(line.contains("ir=<unset>"), "{line}");
        assert!(line.contains("bypass=1"), "{line}");
        assert!(line.contains("frag=<unset>"), "{line}");
        assert!(line.contains("stats=<unset>"), "{line}");
    }

    // 2. Seed store with FABER_IR_CACHE=1 (confirms child fragment cache dir IS passed when enabled).
    let seed = run_faber(
        Some(&pkg),
        &[
            "build",
            "-t",
            "wasm",
            "-o",
            work.path().join("seed_build").to_str().unwrap(),
            pkg_str,
        ],
        &[
            ("HOME", fake_home_str),
            ("PATH", &path_env),
            (IR_CACHE_ENV, "1"),
        ],
        None,
    );
    assert!(
        seed.status.success(),
        "wasm seed failed: {}",
        String::from_utf8_lossy(&seed.stderr)
    );
    assert!(
        store.exists(),
        "FABER_IR_CACHE=1 must seed {}",
        store.display()
    );
    corrupt_one_blob(&store);
    let before = snapshot_tree(&store);
    pause_for_mtime_granularity();

    // 3. Pre-seeded build -t wasm and emit -t wasm with --no-ir-cache leave store untouched and strip child env.
    for (name, args) in [
        (
            "build -t wasm (preseeded)",
            vec![
                "build",
                "-t",
                "wasm",
                "--no-ir-cache",
                "-o",
                work.path().join("bypass_build").to_str().unwrap(),
                pkg_str,
            ],
        ),
        (
            "emit -t wasm (preseeded)",
            vec![
                "emit",
                "-t",
                "wasm",
                "--no-ir-cache",
                "-o",
                work.path().join("bypass_emit.wasm").to_str().unwrap(),
                pkg_str,
            ],
        ),
    ] {
        let counts_path = work.path().join(format!("{name}.json").replace(' ', "_"));
        let out = run_faber(
            Some(&pkg),
            &args,
            &[
                ("HOME", fake_home_str),
                ("PATH", &path_env),
                (IR_CACHE_ENV, "1"),
                (FRAG_DIR_ENV, inherited_frag.to_str().unwrap()),
                (FRAG_STATS_ENV, inherited_stats.to_str().unwrap()),
            ],
            Some(&counts_path),
        );
        assert!(
            out.status.success(),
            "{name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let counts = read_counts(&counts_path);
        assert_eq!(counts["plugin"]["launches"], 1, "{name}: {counts}");
        assert_zero_cache_activity(&counts, name);
    }
    let after = snapshot_tree(&store);
    assert_store_untouched(&before, &after, "build/emit -t wasm");
    let full_log = fs::read_to_string(&child_env_log).expect("read child env log");
    let lines: Vec<&str> = full_log.lines().collect();
    assert_eq!(lines.len(), 5, "{full_log}");
    assert!(
        lines[2].contains("frag="),
        "seed build should set frag dir: {}",
        lines[2]
    );
    assert!(
        !lines[2].contains("frag=<unset>"),
        "seed build should set frag dir: {}",
        lines[2]
    );
    for line in &lines[3..] {
        assert!(line.contains("ir=<unset>"), "{line}");
        assert!(line.contains("bypass=1"), "{line}");
        assert!(line.contains("frag=<unset>"), "{line}");
        assert!(line.contains("stats=<unset>"), "{line}");
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn ir_export_commands_never_create_or_mutate_cache_under_opt_in() {
    let work = tempfile::tempdir().expect("tempdir");
    let source = work.path().join("standalone.fab");
    fs::write(&source, "main {\n    let int x ← 1\n    assert x ≡ 1\n}\n").expect("write source");
    let store = work.path().join(STORE_REL);
    let dual = work.path().join("dual.fab");
    let rev = work.path().join("rev.json");
    let stripped = work.path().join("stripped.fab");

    let export = run_faber(
        Some(work.path()),
        &[
            "ir",
            "export-dual",
            source.to_str().unwrap(),
            "-o",
            dual.to_str().unwrap(),
            "--reversal",
            rev.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        export.status.success(),
        "ir export-dual failed: {}",
        String::from_utf8_lossy(&export.stderr)
    );
    assert!(
        !store.exists(),
        "ir export-dual must not create {}",
        store.display()
    );

    let strip = run_faber(
        Some(work.path()),
        &[
            "ir",
            "strip-dual",
            dual.to_str().unwrap(),
            "-o",
            stripped.to_str().unwrap(),
            "--reversal",
            rev.to_str().unwrap(),
        ],
        &[(IR_CACHE_ENV, "1")],
        None,
    );
    assert!(
        strip.status.success(),
        "ir strip-dual failed: {}",
        String::from_utf8_lossy(&strip.stderr)
    );
    assert!(
        !store.exists(),
        "ir strip-dual must not create {}",
        store.display()
    );
}
