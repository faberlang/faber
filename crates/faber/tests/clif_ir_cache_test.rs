//! End-to-end live CLI verification of default-on `faber build --target clif` IR caching (#610).
#![cfg(all(feature = "mir-clif", feature = "prebuilt-clif-runtime"))]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const STORE_REL: &str = "target/faber/ir/v2";

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out);
            } else if path.is_file() {
                let rel = path.strip_prefix(base).unwrap_or(&path).to_path_buf();
                let bytes = fs::read(&path).expect("read store file");
                out.insert(rel, bytes);
            }
        }
    }
    let mut out = BTreeMap::new();
    if root.exists() {
        walk(root, root, &mut out);
    }
    out
}

fn find_mir_blob_files(root: &Path) -> Vec<PathBuf> {
    let mut blobs: Vec<PathBuf> = snapshot_tree(root)
        .into_keys()
        .filter(|rel| {
            let mut comps = rel.components().map(|c| c.as_os_str());
            comps.next() == Some(std::ffi::OsStr::new("blobs"))
        })
        .map(|rel| root.join(rel))
        .collect();
    blobs.sort();
    blobs
}

fn find_output_blob_files(root: &Path) -> Vec<PathBuf> {
    let outputs_blobs = root.join("outputs/blobs");
    let mut blobs: Vec<PathBuf> = snapshot_tree(&outputs_blobs)
        .into_keys()
        .map(|rel| outputs_blobs.join(rel))
        .collect();
    blobs.sort();
    blobs
}

fn find_output_index_files(root: &Path) -> Vec<PathBuf> {
    let outputs_index = root.join("outputs/index");
    let mut indexes: Vec<PathBuf> = snapshot_tree(&outputs_index)
        .into_keys()
        .map(|rel| outputs_index.join(rel))
        .collect();
    indexes.sort();
    indexes
}

#[cfg(unix)]
fn set_tree_mode(root: &Path, dir_mode: u32, file_mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    fn walk(dir: &Path, dir_mode: u32, file_mode: u32) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, dir_mode, file_mode);
                fs::set_permissions(&path, fs::Permissions::from_mode(dir_mode))
                    .expect("chmod dir");
            } else if path.is_file() {
                fs::set_permissions(&path, fs::Permissions::from_mode(file_mode))
                    .expect("chmod file");
            }
        }
    }
    if root.exists() {
        walk(root, dir_mode, file_mode);
        fs::set_permissions(root, fs::Permissions::from_mode(dir_mode)).expect("chmod root");
    }
}

fn build_clif_with_phases(
    pkg_root: &Path,
    out_dir: &Path,
    extra_args: &[&str],
) -> (std::process::Output, serde_json::Value) {
    let phase_dir = tempfile::tempdir().expect("phase tempdir");
    let phase_file = phase_dir.path().join("phases.json");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    cmd.current_dir(pkg_root)
        .env("FABER_PHASE_COUNTS_PATH", &phase_file)
        .args(["build", "--target", "clif", "-o"])
        .arg(out_dir)
        .args(extra_args);
    let output = cmd.output().expect("spawn faber build --target clif");
    let phases: serde_json::Value = if phase_file.is_file() {
        serde_json::from_slice(&fs::read(&phase_file).expect("read phase file"))
            .expect("parse phase JSON")
    } else {
        serde_json::Value::Null
    };
    (output, phases)
}

fn count_object_files(dir: &Path) -> usize {
    fs::read_dir(dir)
        .expect("read out_dir")
        .filter_map(Result::ok)
        .filter(|entry| {
            let ext = entry
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_owned);
            matches!(ext.as_deref(), Some("o" | "obj"))
        })
        .count()
}

fn build_and_run_clif(
    pkg_root: &Path,
    out_dir: &Path,
    bin_name: &str,
    ir_cache: Option<&str>,
    bypass: Option<&str>,
) -> String {
    build_and_run_clif_expect_objects(pkg_root, out_dir, bin_name, ir_cache, bypass, Some(1))
}

fn build_and_run_clif_expect_objects(
    pkg_root: &Path,
    out_dir: &Path,
    bin_name: &str,
    ir_cache: Option<&str>,
    bypass: Option<&str>,
    expected_objects: Option<usize>,
) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    cmd.current_dir(pkg_root)
        .args(["build", "--target", "clif", "-o"])
        .arg(out_dir);
    if ir_cache.is_none() || bypass.is_some() {
        cmd.arg("--no-ir-cache");
    }
    let build = cmd.output().expect("spawn faber build --target clif");
    assert!(
        build.status.success(),
        "faber build failed: stdout={} stderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    if let Some(expected) = expected_objects {
        assert_eq!(
            count_object_files(out_dir),
            expected,
            "unexpected object file count in {}",
            out_dir.display()
        );
    }
    let exe_name = if cfg!(windows) {
        format!("{bin_name}.exe")
    } else {
        bin_name.to_owned()
    };
    let run = Command::new(out_dir.join(exe_name))
        .current_dir(pkg_root)
        .output()
        .expect("run linked executable");
    assert!(
        run.status.success(),
        "executable failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).into_owned()
}

fn write_diamond_package(pkg_root: &Path, name: &str, shared_body: &str) {
    fs::create_dir_all(pkg_root.join("src")).expect("create src");
    fs::write(
        pkg_root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n"
        ),
    )
    .expect("write faber.toml");
    fs::write(
        pkg_root.join("src/shared.fab"),
        format!(
            r#"+++
locale = "en"
+++

@ public
class Item {{
    let signed base
}}

@ public
fn score(Item item) → signed {{
    return {shared_body}
}}
"#
        ),
    )
    .expect("write shared.fab");
    fs::write(
        pkg_root.join("src/left.fab"),
        r#"+++
locale = "en"
+++

import from "./shared" shared

@ public
class Box {
    let signed value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((signed) capture → signed f, signed x) → signed {
    return f(x)
}

@ public
fn compute(Box b) → signed {
    let signed bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (signed n) capture → signed ∴ n + bias, 3)
}

@ public
fn label(Tag t) → signed {
    switch t {
        case Tag.low {
            return 10
        }
        case Tag.high {
            return 20
        }
    }
}
"#,
    )
    .expect("write left.fab");
    fs::write(
        pkg_root.join("src/right.fab"),
        r#"+++
locale = "en"
+++

import from "./shared" shared

@ public
class Box {
    let signed value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((signed) capture → signed f, signed x) → signed {
    return f(x)
}

@ public
fn compute(Box b) → signed {
    let signed bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (signed n) capture → signed ∴ n + bias + 100, 5)
}

@ public
fn label(Tag t) → signed {
    switch t {
        case Tag.low {
            return 30
        }
        case Tag.high {
            return 40
        }
    }
}
"#,
    )
    .expect("write right.fab");
    fs::write(
        pkg_root.join("src/main.fab"),
        r#"+++
locale = "en"
+++

import from "./left" left
import from "./right" right
import from "./shared" shared

main {
    let signed a ← left.compute(left.Box { value = 4 })
    let signed b ← right.compute(right.Box { value = 6 })
    let signed s ← shared.score(shared.Item { base = 5 })
    print a
    print b
    print left.label(left.Tag.high)
    print right.label(right.Tag.low)
    print s
}
"#,
    )
    .expect("write main.fab");
}

#[test]
fn clif_build_ir_cache_opt_out_bypass_cold_warm_mixed_and_corrupt_recovery() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("diamond");
    let store = pkg.join(STORE_REL);
    write_diamond_package(&pkg, "diamond", "item.base * 2");

    // 1. Clean build (--no-ir-cache): zero store created.
    let clean_v1 = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-v1"),
        "diamond",
        None,
        None,
    );
    assert!(
        !store.exists(),
        "bypassed CLIF build must not create IR cache store"
    );

    // 2. Explicit --no-ir-cache build: zero store created.
    let bypassed = build_and_run_clif(
        &pkg,
        &temp.path().join("out-bypass"),
        "diamond",
        Some("1"),
        Some("1"),
    );
    assert_eq!(bypassed, clean_v1);
    assert!(
        !store.exists(),
        "bypassed CLIF build must not create IR cache store"
    );

    // 3. Cold publish (default-on): store created with blobs matching 3 sibling modules.
    let cold = build_and_run_clif(
        &pkg,
        &temp.path().join("out-cold"),
        "diamond",
        Some("1"),
        None,
    );
    assert_eq!(cold, clean_v1);
    assert!(
        store.is_dir(),
        "default CLIF build must create target/faber/ir/v2"
    );
    let cold_mir_blobs = find_mir_blob_files(&store);
    assert_eq!(
        cold_mir_blobs.len(),
        3,
        "expected 3 cached local sibling MIR blobs (shared, left, right), found {cold_mir_blobs:?}"
    );
    let cold_output_indexes = find_output_index_files(&store);
    assert_eq!(
        cold_output_indexes.len(),
        1,
        "expected 1 L1 output index entry, found {cold_output_indexes:?}"
    );
    let cold_snapshot = snapshot_tree(&store);

    // 4. Warm repeat (default-on): L1 hit with zero object files and exact same store state.
    let warm = build_and_run_clif_expect_objects(
        &pkg,
        &temp.path().join("out-warm"),
        "diamond",
        Some("1"),
        None,
        Some(0),
    );
    assert_eq!(warm, clean_v1);
    let warm_snapshot = snapshot_tree(&store);
    assert_eq!(
        warm_snapshot, cold_snapshot,
        "warm repeat must reuse existing cache entries without rewriting store state"
    );

    // 5. Edited-provider mixed relink: edit only shared.fab body.
    write_diamond_package(&pkg, "diamond", "item.base * 3 + 1");
    let clean_v2 = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-v2"),
        "diamond",
        None,
        None,
    );
    assert_ne!(clean_v2, clean_v1);

    let mixed = build_and_run_clif(
        &pkg,
        &temp.path().join("out-mixed"),
        "diamond",
        Some("1"),
        None,
    );
    assert_eq!(mixed, clean_v2);
    let mixed_mir_blobs = find_mir_blob_files(&store);
    assert_eq!(
        mixed_mir_blobs.len(),
        4,
        "only edited shared.fab should publish a new MIR blob (3 original + 1 updated = 4), found {mixed_mir_blobs:?}"
    );

    // 6. Corrupt cache recovery: truncate every cached MIR and L1 output blob on disk.
    for blob in mixed_mir_blobs
        .iter()
        .chain(find_output_blob_files(&store).iter())
    {
        fs::write(blob, b"(mir (schema 4) (program (truncated").expect("corrupt blob");
    }
    let recovered = build_and_run_clif(
        &pkg,
        &temp.path().join("out-recover"),
        "diamond",
        Some("1"),
        None,
    );
    assert_eq!(recovered, clean_v2);
}

#[test]
fn clif_build_ir_cache_reordered_declarations_match_clean_build() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("reorder");
    fs::create_dir_all(pkg.join("src")).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"reorder\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write faber.toml");
    let provider_v1 = r#"+++
locale = "en"
+++

@ public
class Pair {
    let signed first
    let signed second
}

@ public
enum Mode {
    add,
    sub
}

@ public
fn alpha(Pair p) → signed {
    return p.first * 10 + p.second
}

@ public
fn beta(Mode m, signed x) → signed {
    switch m {
        case Mode.add {
            return x + 7
        }
        case Mode.sub {
            return x - 7
        }
    }
}
"#;
    let provider_v2 = r#"+++
locale = "en"
+++

@ public
fn beta(Mode m, signed x) → signed {
    switch m {
        case Mode.add {
            return x + 7
        }
        case Mode.sub {
            return x - 7
        }
    }
}

@ public
enum Mode {
    sub,
    add
}

@ public
fn alpha(Pair p) → signed {
    return p.first * 10 + p.second
}

@ public
class Pair {
    let signed second
    let signed first
}
"#;
    fs::write(pkg.join("src/provider.fab"), provider_v1).expect("write provider v1");
    fs::write(
        pkg.join("src/sibling.fab"),
        r#"+++
locale = "en"
+++

import from "./provider" provider

@ public
fn summarize(signed a, signed b) → signed {
    let provider.Pair p ← provider.Pair { first = a, second = b }
    return provider.alpha(p) + provider.beta(provider.Mode.add, a) + provider.beta(provider.Mode.sub, b)
}
"#,
    )
    .expect("write sibling.fab");
    fs::write(
        pkg.join("src/main.fab"),
        r#"+++
locale = "en"
+++

import from "./provider" provider
import from "./sibling" sibling

main {
    let provider.Pair p ← provider.Pair { first = 4, second = 9 }
    print provider.alpha(p)
    print provider.beta(provider.Mode.add, 10)
    print provider.beta(provider.Mode.sub, 10)
    print sibling.summarize(4, 9)
}
"#,
    )
    .expect("write main.fab");

    let v1 = build_and_run_clif(
        &pkg,
        &temp.path().join("out-v1"),
        "reorder",
        Some("1"),
        None,
    );
    assert_eq!(v1, "49\n17\n3\n62\n");

    fs::write(pkg.join("src/provider.fab"), provider_v2).expect("write provider v2");
    let clean_v2 = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-v2"),
        "reorder",
        None,
        None,
    );
    let cached_v2 = build_and_run_clif(
        &pkg,
        &temp.path().join("out-cached-v2"),
        "reorder",
        Some("1"),
        None,
    );
    assert_eq!(cached_v2, clean_v2);
    assert_eq!(cached_v2, "49\n17\n3\n62\n");
}

#[test]
fn clif_build_ir_cache_keeps_kernel_packages_refused_without_creating_store() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("kernelpkg");
    let store = pkg.join(STORE_REL);
    fs::create_dir_all(pkg.join("src")).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"kernelpkg\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write faber.toml");
    fs::write(
        pkg.join("src/k.fab"),
        r#"+++
locale = "en"
+++

@ public
@ kernel
fn add_f32(f32 a, f32 b) → f32 {
    return a + b
}
"#,
    )
    .expect("write k.fab");
    fs::write(
        pkg.join("src/main.fab"),
        r#"+++
locale = "en"
+++

import from "./k" k

main {
    print k.add_f32(1.0, 2.0)
}
"#,
    )
    .expect("write main.fab");

    let uncached = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(&pkg)
        .args(["build", "--target", "clif", "--no-ir-cache", "-o"])
        .arg(temp.path().join("out-uncached"))
        .output()
        .expect("spawn uncached kernel build");
    let cached = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(&pkg)
        .args(["build", "--target", "clif", "-o"])
        .arg(temp.path().join("out-cached"))
        .output()
        .expect("spawn cached kernel build");
    assert!(!uncached.status.success());
    assert!(!cached.status.success());
    assert_eq!(uncached.status.code(), cached.status.code());
    assert!(
        !store.exists(),
        "refused kernel package must not create plain-host MIR cache store"
    );
}

fn exe_file_name(bin_name: &str) -> String {
    if cfg!(windows) {
        format!("{bin_name}.exe")
    } else {
        bin_name.to_owned()
    }
}

#[test]
fn clif_l1_output_cache_cold_to_warm_exact_parity_and_phase_counts() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("l1parity");
    let store = pkg.join(STORE_REL);
    write_diamond_package(&pkg, "l1parity", "item.base * 2");

    let out_cold = temp.path().join("out-cold");
    let (cold_out, cold_phases) = build_clif_with_phases(&pkg, &out_cold, &[]);
    assert!(
        cold_out.status.success(),
        "cold build failed: {}",
        String::from_utf8_lossy(&cold_out.stderr)
    );
    assert_eq!(count_object_files(&out_cold), 1);
    assert_eq!(find_output_index_files(&store).len(), 1);
    assert_eq!(cold_phases["ir_cache"]["exact_hits"].as_u64(), Some(0));

    let exe_name = exe_file_name("l1parity");
    let cold_exe = out_cold.join(&exe_name);
    let cold_bytes = fs::read(&cold_exe).expect("read cold executable");
    #[cfg(unix)]
    let cold_mode = {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(&cold_exe)
            .expect("stat cold exe")
            .permissions()
            .mode()
            & 0o7777
    };
    let cold_run = Command::new(&cold_exe).output().expect("run cold exe");
    assert!(cold_run.status.success());

    let store_before = snapshot_tree(&store);

    // Warm L1 hit into a DIFFERENT output directory with the same executable basename.
    let out_warm = temp.path().join("out-warm-different-dir");
    let (warm_out, warm_phases) = build_clif_with_phases(&pkg, &out_warm, &[]);
    assert!(
        warm_out.status.success(),
        "warm build failed: {}",
        String::from_utf8_lossy(&warm_out.stderr)
    );
    assert_eq!(
        count_object_files(&out_warm),
        0,
        "warm L1 hit must skip compilation/linking"
    );
    assert_eq!(warm_phases["ir_cache"]["exact_hits"].as_u64(), Some(1));
    assert_eq!(
        warm_phases["preflight"]["modules_analyzed"].as_u64(),
        Some(0)
    );
    assert_eq!(warm_phases["prepare"]["modules_analyzed"].as_u64(), Some(0));

    let warm_exe = out_warm.join(&exe_name);
    let warm_bytes = fs::read(&warm_exe).expect("read warm executable");
    assert_eq!(warm_bytes, cold_bytes, "warm L1 hit must be byte-exact");
    assert_eq!(
        warm_out.stderr, cold_out.stderr,
        "warm L1 hit must replay identical warning stderr"
    );
    assert_eq!(
        String::from_utf8_lossy(&warm_out.stdout).trim(),
        warm_exe.display().to_string(),
        "warm L1 hit must print destination executable path"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let warm_mode = fs::metadata(&warm_exe)
            .expect("stat warm exe")
            .permissions()
            .mode()
            & 0o7777;
        assert_eq!(warm_mode, cold_mode, "warm L1 hit must preserve unix_mode");
        assert_ne!(
            warm_mode & 0o111,
            0,
            "warm L1 hit executable must remain executable"
        );
    }
    let warm_run = Command::new(&warm_exe).output().expect("run warm exe");
    assert_eq!(warm_run.status.code(), cold_run.status.code());
    assert_eq!(warm_run.stdout, cold_run.stdout);
    assert_eq!(
        snapshot_tree(&store),
        store_before,
        "warm L1 hit must not mutate cache store"
    );
}

#[cfg(unix)]
#[test]
fn clif_l1_output_cache_readonly_store_and_independent_inode() {
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("l1ro");
    let store = pkg.join(STORE_REL);
    write_diamond_package(&pkg, "l1ro", "item.base * 4");

    let out_cold = temp.path().join("out-cold");
    let (cold_out, _) = build_clif_with_phases(&pkg, &out_cold, &[]);
    assert!(cold_out.status.success());
    let exe_name = exe_file_name("l1ro");
    let cold_bytes = fs::read(out_cold.join(&exe_name)).expect("read cold exe");
    let blob_paths = find_output_blob_files(&store);
    assert!(!blob_paths.is_empty());
    let blobs_before: BTreeMap<PathBuf, Vec<u8>> = blob_paths
        .iter()
        .map(|p| (p.clone(), fs::read(p).expect("read blob")))
        .collect();
    let blob_inodes: Vec<(u64, u64)> = blob_paths
        .iter()
        .map(|p| {
            let m = fs::metadata(p).expect("stat blob");
            (m.dev(), m.ino())
        })
        .collect();

    set_tree_mode(&store, 0o555, 0o444);

    let out_warm = temp.path().join("out-warm-ro");
    let (warm_out, warm_phases) = build_clif_with_phases(&pkg, &out_warm, &[]);
    // Restore writable permissions before any panic/drop so tempdir cleanup succeeds.
    set_tree_mode(&store, 0o755, 0o644);

    assert!(
        warm_out.status.success(),
        "warm L1 hit failed against read-only store: {}",
        String::from_utf8_lossy(&warm_out.stderr)
    );
    assert_eq!(warm_phases["ir_cache"]["exact_hits"].as_u64(), Some(1));
    assert_eq!(count_object_files(&out_warm), 0);

    let warm_exe = out_warm.join(&exe_name);
    let warm_meta = fs::metadata(&warm_exe).expect("stat warm exe");
    assert!(
        !blob_inodes.contains(&(warm_meta.dev(), warm_meta.ino())),
        "materialized executable must have an independent inode from every cache blob"
    );
    assert_eq!(fs::read(&warm_exe).expect("read warm exe"), cold_bytes);

    // Mutate and chmod the materialized executable; cached L1 blobs must stay untouched.
    fs::set_permissions(&warm_exe, fs::Permissions::from_mode(0o600)).expect("chmod warm exe");
    fs::write(&warm_exe, b"corrupted user copy").expect("mutate warm exe");
    for (path, expected) in &blobs_before {
        assert_eq!(
            &fs::read(path).expect("re-read blob"),
            expected,
            "mutating materialized executable must never mutate cached blob {}",
            path.display()
        );
    }

    // Subsequent warm hit must still return the original uncorrupted executable.
    let out_warm2 = temp.path().join("out-warm-after-mutate");
    let (warm2_out, warm2_phases) = build_clif_with_phases(&pkg, &out_warm2, &[]);
    assert!(warm2_out.status.success());
    assert_eq!(warm2_phases["ir_cache"]["exact_hits"].as_u64(), Some(1));
    assert_eq!(
        fs::read(out_warm2.join(&exe_name)).expect("read warm2"),
        cold_bytes
    );
}

#[test]
fn clif_l1_output_cache_invalidations_and_no_ir_cache() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("l1inv");
    let store = pkg.join(STORE_REL);
    write_diamond_package(&pkg, "l1inv", "item.base * 2");

    // 1. Cold build seeds the cache.
    let out_cold = temp.path().join("out-cold");
    let (cold_out, _) = build_clif_with_phases(&pkg, &out_cold, &[]);
    assert!(cold_out.status.success());
    let seeded_snapshot = snapshot_tree(&store);

    // 2. --no-ir-cache against seeded store must not hit L1 or mutate cache.
    let out_bypass = temp.path().join("out-bypass");
    let (bypass_out, bypass_phases) = build_clif_with_phases(&pkg, &out_bypass, &["--no-ir-cache"]);
    assert!(bypass_out.status.success());
    assert_eq!(
        count_object_files(&out_bypass),
        1,
        "--no-ir-cache must bypass L1"
    );
    assert_eq!(bypass_phases["ir_cache"]["exact_hits"].as_u64(), Some(0));
    assert_eq!(snapshot_tree(&store), seeded_snapshot);

    // 3. Edit local .fab -> invalidates L1 (0 false hits).
    write_diamond_package(&pkg, "l1inv", "item.base * 5");
    let out_edit = temp.path().join("out-edit");
    let (edit_out, _) = build_clif_with_phases(&pkg, &out_edit, &[]);
    assert!(edit_out.status.success());
    assert_eq!(
        count_object_files(&out_edit),
        1,
        "local .fab edit must miss L1"
    );
    let edit_run = Command::new(out_edit.join(exe_file_name("l1inv")))
        .output()
        .expect("run edited exe");
    assert_eq!(
        String::from_utf8_lossy(&edit_run.stdout),
        "23\n135\n20\n30\n25\n"
    );

    // 4. Edit faber.toml (version bump) -> invalidates L1.
    let manifest_path = pkg.join("faber.toml");
    let manifest_v2 = fs::read_to_string(&manifest_path)
        .expect("read manifest")
        .replace("version = \"1.0.0\"", "version = \"1.0.1\"");
    fs::write(&manifest_path, manifest_v2).expect("write manifest v2");
    let out_manifest = temp.path().join("out-manifest");
    let (manifest_out, _) = build_clif_with_phases(&pkg, &out_manifest, &[]);
    assert!(manifest_out.status.success());
    assert_eq!(
        count_object_files(&out_manifest),
        1,
        "faber.toml change must invalidate L1"
    );

    // 5. Corrupt L1 index JSON -> fails closed and rebuilds cleanly.
    for idx in find_output_index_files(&store) {
        fs::write(&idx, b"{corrupt json").expect("corrupt index");
    }
    let out_corrupt_idx = temp.path().join("out-corrupt-idx");
    let (recover_out, _) = build_clif_with_phases(&pkg, &out_corrupt_idx, &[]);
    assert!(recover_out.status.success());
    assert_eq!(
        count_object_files(&out_corrupt_idx),
        1,
        "corrupt L1 index must fail closed and rebuild"
    );

    // 6. Changing warning/diagnostic flags invalidates L1 key cleanly.
    let out_diag = temp.path().join("out-diag");
    let (diag_out, _) = build_clif_with_phases(&pkg, &out_diag, &["--deny-warnings"]);
    assert!(diag_out.status.success());
    assert_eq!(
        count_object_files(&out_diag),
        1,
        "changing diagnostic policy flags must invalidate L1"
    );
}

#[test]
fn clif_l1_output_cache_invalidates_on_imported_library_edit() {
    let temp = tempfile::tempdir().expect("tempdir");
    let lib_home = temp.path().join("libhome");
    let lib_dir = lib_home.join("extlib");
    let lib_src = lib_dir.join("src");
    fs::create_dir_all(&lib_src).expect("create extlib src");
    fs::write(
        lib_dir.join("faber.toml"),
        "[package]\nname = \"extlib\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"extlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write lib manifest");
    fs::write(
        lib_src.join("math.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn bump(signed x) → signed {\n    return x + 10\n}\n",
    )
    .expect("write extlib v1");

    let pkg = temp.path().join("consumer");
    fs::create_dir_all(pkg.join("src")).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        format!(
            "[package]\nname = \"consumer\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"{}\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
            lib_home.display()
        ),
    )
    .expect("write consumer manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"extlib:math\" math\nimport from \"norma:console\" let console\n\nmain {\n    console.out ⇇ \"§\\n\"(math.bump(5))\n}\n",
    )
    .expect("write consumer main");

    let run_build = |out: &Path| {
        let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .current_dir(&pkg)
            .args(["build", "--target", "clif", "-o"])
            .arg(out)
            .output()
            .expect("spawn consumer build");
        assert!(
            output.status.success(),
            "consumer build failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let run = Command::new(out.join(exe_file_name("consumer")))
            .output()
            .expect("run consumer");
        String::from_utf8_lossy(&run.stdout).into_owned()
    };

    let out1 = temp.path().join("out-1");
    assert_eq!(run_build(&out1), "15\n");
    assert_eq!(count_object_files(&out1), 1);

    let out2 = temp.path().join("out-2");
    assert_eq!(run_build(&out2), "15\n");
    assert_eq!(count_object_files(&out2), 0, "repeat should hit L1");

    // Edit imported library source -> must invalidate L1 with 0 false hits.
    fs::write(
        lib_src.join("math.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn bump(signed x) → signed {\n    return x + 99\n}\n",
    )
    .expect("write extlib v2");
    let out3 = temp.path().join("out-3");
    assert_eq!(run_build(&out3), "104\n");
    assert_eq!(
        count_object_files(&out3),
        1,
        "imported library edit must invalidate L1"
    );
}

#[test]
fn clif_l1_output_cache_doctor_healthy_and_clean_zero_bytes() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("l1ops");
    let store = pkg.join(STORE_REL);
    write_diamond_package(&pkg, "l1ops", "item.base * 2");

    let out_cold = temp.path().join("out-cold");
    let (cold_out, _) = build_clif_with_phases(&pkg, &out_cold, &[]);
    assert!(cold_out.status.success());
    assert!(store.is_dir());

    let doctor = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(&pkg)
        .args(["cache", "doctor", "--json"])
        .arg(&pkg)
        .output()
        .expect("spawn faber cache doctor");
    assert!(
        doctor.status.success(),
        "cache doctor failed: {}",
        String::from_utf8_lossy(&doctor.stderr)
    );
    let doctor_json: serde_json::Value =
        serde_json::from_slice(&doctor.stdout).expect("parse doctor JSON");
    assert_eq!(doctor_json["healthy"].as_bool(), Some(true));
    assert_eq!(doctor_json["error_count"].as_u64(), Some(0));
    assert!(
        doctor_json["checked_output_indexes"].as_u64().unwrap_or(0) >= 1,
        "doctor must audit CLIF L1 output index: {doctor_json}"
    );

    let clean = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(&pkg)
        .args(["cache", "clean", "--json"])
        .arg(&pkg)
        .output()
        .expect("spawn faber cache clean");
    assert!(
        clean.status.success(),
        "cache clean failed: {}",
        String::from_utf8_lossy(&clean.stderr)
    );
    let clean_json: serde_json::Value =
        serde_json::from_slice(&clean.stdout).expect("parse clean JSON");
    assert_eq!(
        clean_json["bytes_after"].as_u64(),
        Some(0),
        "cache clean must leave 0 B: {clean_json}"
    );
}

#[test]
fn clif_build_ir_cache_imported_function_params_hit_and_invalidate() {
    let temp = tempfile::tempdir().expect("tempdir");
    let pkg = temp.path().join("impparams");
    let store = pkg.join(STORE_REL);
    fs::create_dir_all(pkg.join("src")).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"impparams\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write faber.toml");

    let provider_v1 = r#"+++
locale = "en"
+++

@ public
fn add_bias(signed x, signed bias coalesce 10) → signed {
    return x + bias
}

@ public
fn read_ref(ref list<signed> xs) → signed {
    return xs[0] * 2
}

@ public
fn pair_score(signed a coalesce 1, signed b coalesce 2) → signed {
    return a * 10 + b
}

@ public
fn typed_opt(signed ∪ none x coalesce null) → signed {
    if x ≡ null {
        return 3
    }
    return x
}
"#;
    let caller_source = r#"+++
locale = "en"
+++

import from "./provider" provider

@ public
fn run_all(signed x) → signed {
    let list<signed> vals ← [x]
    return provider.add_bias(x) + provider.read_ref(vals) + provider.pair_score() + provider.typed_opt()
}
"#;
    let main_v1 = r#"+++
locale = "en"
+++

import from "./caller" caller

main {
    print caller.run_all(5)
}
"#;
    let main_v2 = r#"+++
locale = "en"
+++

import from "./caller" caller

fn extra_local(signed n) → signed {
    return n + 100
}

main {
    print caller.run_all(5)
    print extra_local(1)
}
"#;
    fs::write(pkg.join("src/provider.fab"), provider_v1).expect("write provider v1");
    fs::write(pkg.join("src/caller.fab"), caller_source).expect("write caller");
    fs::write(pkg.join("src/main.fab"), main_v1).expect("write main v1");

    let run_exe = |out: &Path| {
        let run = Command::new(out.join(exe_file_name("impparams")))
            .output()
            .expect("run impparams");
        assert!(
            run.status.success(),
            "run failed: stdout={} stderr={}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        String::from_utf8_lossy(&run.stdout).into_owned()
    };

    // 1. Cold build: both provider.fab and caller.fab must publish HostMirCache blobs.
    let out_cold = temp.path().join("out-cold");
    let (cold_out, _) = build_clif_with_phases(&pkg, &out_cold, &[]);
    assert!(
        cold_out.status.success(),
        "cold build failed: {}",
        String::from_utf8_lossy(&cold_out.stderr)
    );
    // add_bias(5) = 15, read_ref([5]) = 10, pair_score() = 12, typed_opt() = 3 => 40
    assert_eq!(run_exe(&out_cold), "40\n");
    assert_eq!(
        find_mir_blob_files(&store).len(),
        2,
        "both provider.fab and caller.fab (with imported default/ref params) must be cached"
    );

    // 2. Unrelated edit in main.fab: L1 misses, both provider and caller must hit HostMirCache.
    fs::write(pkg.join("src/main.fab"), main_v2).expect("write main v2");
    let out_unrelated = temp.path().join("out-unrelated");
    let (unrelated_out, unrelated_phases) = build_clif_with_phases(&pkg, &out_unrelated, &[]);
    assert!(
        unrelated_out.status.success(),
        "unrelated edit build failed: {}",
        String::from_utf8_lossy(&unrelated_out.stderr)
    );
    assert_eq!(run_exe(&out_unrelated), "40\n101\n");
    assert_eq!(
        unrelated_phases["ir_cache"]["exact_hits"].as_u64(),
        Some(2),
        "unrelated main.fab edit must hit HostMirCache for both provider and caller: {unrelated_phases}"
    );

    // 3. Edit imported default value (10 -> 25): caller must miss and reflect new default.
    let provider_default = provider_v1.replace("coalesce 10", "coalesce 25");
    fs::write(pkg.join("src/provider.fab"), &provider_default).expect("write provider default");
    let clean_default = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-default"),
        "impparams",
        None,
        None,
    );
    let out_default = temp.path().join("out-default");
    let (default_out, default_phases) = build_clif_with_phases(&pkg, &out_default, &[]);
    assert!(
        default_out.status.success(),
        "default edit build failed: {}",
        String::from_utf8_lossy(&default_out.stderr)
    );
    let default_stdout = run_exe(&out_default);
    assert_eq!(default_stdout, clean_default);
    assert_eq!(default_stdout, "55\n101\n");
    assert_eq!(
        default_phases["ir_cache"]["exact_hits"].as_u64(),
        Some(0),
        "changing imported default value must invalidate both provider and caller: {default_phases}"
    );

    // 4. Edit imported parameter mode (ref list<int> -> owned list<int>): must invalidate cleanly.
    let provider_mode = provider_default.replace("ref list<signed> xs", "list<signed> xs");
    fs::write(pkg.join("src/provider.fab"), &provider_mode).expect("write provider mode");
    let clean_mode = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-mode"),
        "impparams",
        None,
        None,
    );
    let out_mode = temp.path().join("out-mode");
    let (mode_out, mode_phases) = build_clif_with_phases(&pkg, &out_mode, &[]);
    assert!(
        mode_out.status.success(),
        "mode edit build failed: {}",
        String::from_utf8_lossy(&mode_out.stderr)
    );
    assert_eq!(run_exe(&out_mode), clean_mode);
    assert_eq!(
        mode_phases["ir_cache"]["exact_hits"].as_u64(),
        Some(0),
        "changing imported parameter mode must invalidate caller: {mode_phases}"
    );

    // 5. Reorder imported parameters (a=1, b=2 -> b=1, a=2): must invalidate and change output.
    let provider_order = provider_mode.replace(
        "fn pair_score(signed a coalesce 1, signed b coalesce 2)",
        "fn pair_score(signed b coalesce 1, signed a coalesce 2)",
    );
    fs::write(pkg.join("src/provider.fab"), &provider_order).expect("write provider order");
    let clean_order = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-order"),
        "impparams",
        None,
        None,
    );
    let out_order = temp.path().join("out-order");
    let (order_out, order_phases) = build_clif_with_phases(&pkg, &out_order, &[]);
    assert!(
        order_out.status.success(),
        "order edit build failed: {}",
        String::from_utf8_lossy(&order_out.stderr)
    );
    let order_stdout = run_exe(&out_order);
    assert_eq!(order_stdout, clean_order);
    assert_eq!(order_stdout, "64\n101\n");
    assert_eq!(
        order_phases["ir_cache"]["exact_hits"].as_u64(),
        Some(0),
        "reordering imported parameters must invalidate caller: {order_phases}"
    );

    // 6. Change imported parameter type (int ∪ none x coalesce null -> int x coalesce 9).
    let provider_typed = provider_order.replace(
        "fn typed_opt(signed ∪ none x coalesce null) → signed {\n    if x ≡ null {\n        return 3\n    }\n    return x\n}",
        "fn typed_opt(signed x coalesce 9) → signed {\n    return x\n}",
    );
    fs::write(pkg.join("src/provider.fab"), &provider_typed).expect("write provider typed");
    let clean_typed = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-typed"),
        "impparams",
        None,
        None,
    );
    let out_typed = temp.path().join("out-typed");
    let (typed_out, typed_phases) = build_clif_with_phases(&pkg, &out_typed, &[]);
    assert!(
        typed_out.status.success(),
        "typed edit build failed: {}",
        String::from_utf8_lossy(&typed_out.stderr)
    );
    let typed_stdout = run_exe(&out_typed);
    assert_eq!(typed_stdout, clean_typed);
    assert_eq!(typed_stdout, "70\n101\n");
    assert_eq!(
        typed_phases["ir_cache"]["exact_hits"].as_u64(),
        Some(0),
        "changing imported parameter type must invalidate caller: {typed_phases}"
    );
}
