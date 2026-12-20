//! End-to-end live CLI verification of `FABER_IR_CACHE=1 faber build --target clif` (#610).
#![cfg(all(feature = "mir-clif", feature = "prebuilt-clif-runtime"))]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";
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

fn find_blob_files(root: &Path) -> Vec<PathBuf> {
    let mut blobs: Vec<PathBuf> = snapshot_tree(root)
        .into_keys()
        .filter(|rel| rel.components().any(|comp| comp.as_os_str() == "blobs"))
        .map(|rel| root.join(rel))
        .collect();
    blobs.sort();
    blobs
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
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    cmd.current_dir(pkg_root)
        .args(["build", "--target", "clif", "-o"])
        .arg(out_dir)
        .env_remove(IR_CACHE_ENV)
        .env_remove(IR_CACHE_BYPASS_ENV);
    if let Some(value) = ir_cache {
        cmd.env(IR_CACHE_ENV, value);
    }
    if let Some(value) = bypass {
        cmd.env(IR_CACHE_BYPASS_ENV, value);
    }
    let build = cmd.output().expect("spawn faber build --target clif");
    assert!(
        build.status.success(),
        "faber build failed: stdout={} stderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert_eq!(
        count_object_files(out_dir),
        1,
        "whole-program CLIF build must emit exactly one object file"
    );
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
    let int base
}}

@ public
fn score(Item item) → int {{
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
    let int value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((int) capture → int f, int x) → int {
    return f(x)
}

@ public
fn compute(Box b) → int {
    let int bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (int n) capture → int ∴ n + bias, 3)
}

@ public
fn label(Tag t) → int {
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
    let int value
}

@ public
enum Tag {
    low,
    high
}

fn _apply((int) capture → int f, int x) → int {
    return f(x)
}

@ public
fn compute(Box b) → int {
    let int bias ← shared.score(shared.Item { base = b.value })
    return _apply(fn (int n) capture → int ∴ n + bias + 100, 5)
}

@ public
fn label(Tag t) → int {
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
    let int a ← left.compute(left.Box { value = 4 })
    let int b ← right.compute(right.Box { value = 6 })
    let int s ← shared.score(shared.Item { base = 5 })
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

    // 1. Default build (FABER_IR_CACHE unset): zero store created.
    let clean_v1 = build_and_run_clif(
        &pkg,
        &temp.path().join("out-clean-v1"),
        "diamond",
        None,
        None,
    );
    assert!(
        !store.exists(),
        "default CLIF build must not create IR cache store"
    );

    // 2. Bypassed build (FABER_IR_CACHE=1 + FABER_IR_CACHE_BYPASS=1): zero store created.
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

    // 3. Cold publish (FABER_IR_CACHE=1): store created with blobs matching 3 sibling modules.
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
        "FABER_IR_CACHE=1 must create target/faber/ir/v1"
    );
    let cold_blobs = find_blob_files(&store);
    assert_eq!(
        cold_blobs.len(),
        3,
        "expected 3 cached local sibling MIR blobs (shared, left, right), found {cold_blobs:?}"
    );
    let cold_snapshot = snapshot_tree(&store);

    // 4. Warm repeat (FABER_IR_CACHE=1): exact same store state (no new blobs or generations).
    let warm = build_and_run_clif(
        &pkg,
        &temp.path().join("out-warm"),
        "diamond",
        Some("1"),
        None,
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
    let mixed_blobs = find_blob_files(&store);
    assert_eq!(
        mixed_blobs.len(),
        4,
        "only edited shared.fab should publish a new blob (3 original + 1 updated = 4), found {mixed_blobs:?}"
    );

    // 6. Corrupt cache recovery: truncate every cached blob on disk.
    for blob in &mixed_blobs {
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
    let int first
    let int second
}

@ public
enum Mode {
    add,
    sub
}

@ public
fn alpha(Pair p) → int {
    return p.first * 10 + p.second
}

@ public
fn beta(Mode m, int x) → int {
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
fn beta(Mode m, int x) → int {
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
fn alpha(Pair p) → int {
    return p.first * 10 + p.second
}

@ public
class Pair {
    let int second
    let int first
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
fn summarize(int a, int b) → int {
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

    let uncached = Command::new(env!("CARGO_BIN_EXE_faber"))
        .current_dir(&pkg)
        .args(["build", "--target", "clif", "-o"])
        .arg(temp.path().join("out-uncached"))
        .env_remove(IR_CACHE_ENV)
        .env_remove(IR_CACHE_BYPASS_ENV)
        .output()
        .expect("spawn uncached kernel build");
    let cached = Command::new(env!("CARGO_BIN_EXE_faber"))
        .current_dir(&pkg)
        .args(["build", "--target", "clif", "-o"])
        .arg(temp.path().join("out-cached"))
        .env(IR_CACHE_ENV, "1")
        .env_remove(IR_CACHE_BYPASS_ENV)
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
