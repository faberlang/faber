//! Cross-module field projection on an imported multi-`size` generic class.
//!
//! A sibling module declares a class with several `size` parameters; another
//! module constructs it, and a test section projects its fields. The merged
//! `struct_type_params` entry and the projection's `Applied` argument list must
//! agree, or package MIR validation refuses the projection with a type argument
//! count mismatch.

use super::*;
#[cfg(feature = "interpreter")]
use radix_mir_interpreter::BufferHost;

const TOKEN: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
class Workspace<size D, size H, size DH, size V, size A, size N, size Q> {
    mut tensor<f32, [D, H]> k
    mut tensor<f32, [DH, V]> v
    mut tensor<f32, [N, Q]> q
}
"#;

const OTHER: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
class Workspace<size A, size B> {
    mut tensor<f32, [A, B]> k
}
"#;

const SHEET: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./token"

class LocalWorkspace<size D, size QD, size KVD> {
    mut tensor<f32, [D]> xn
    mut tensor<f32, [QD]> q
    mut tensor<f32, [KVD]> k
    mut tensor<f32, [KVD]> v
}

@ public
fn build() → token.Workspace<size 2, size 3, size 4, size 5, size 6, size 7, size 8> {
    let tensor<f32, [2, 3]> k ← tf32[2, 3] {}
    let tensor<f32, [4, 5]> v ← tf32[4, 5] {}
    let tensor<f32, [7, 8]> q ← tf32[7, 8] {}
    let tensor<f32, [2]> lxn ← tf32[2] {}
    let tensor<f32, [3]> lq ← tf32[3] {}
    let tensor<f32, [4]> lk ← tf32[4] {}
    let tensor<f32, [4]> lv ← tf32[4] {}
    let LocalWorkspace<size 2, size 3, size 4> local ← LocalWorkspace<size 2, size 3, size 4> {
        xn = lxn,
        q = lq,
        k = lk,
        v = lv
    }
    let tensor<f32, [4]> lkv ← local.k
    return token.Workspace<size 2, size 3, size 4, size 5, size 6, size 7, size 8> {
        k = k,
        v = v,
        q = q
    }
}

+++ faber test
import from "./token"
import from "./other"

test "imported size class field projection" {
    let token.Workspace<size 2, size 3, size 4, size 5, size 6, size 7, size 8> ws ← build()
    let tensor<f32, [2, 3]> kk ← ws.k
    let tensor<f32, [4, 5]> vv ← ws.v
    let tensor<f32, [7, 8]> qq ← ws.q
    let tensor<f32, [2, 3]> o23 ← tf32[2, 3] {}
    let other.Workspace<size 2, size 3> ow ← other.Workspace<size 2, size 3> {
        k = o23
    }
    let tensor<f32, [2, 3]> okk ← ow.k
    assert kk.get([0, 0]) ≡ 0.0 ∷ f32
}
"#;

const MAIN: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./sheet" let sheetModule

main {
    print "ok"
}
"#;

fn write_package(dir: &Path) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "applied-size-field"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("token.fab"), TOKEN).expect("write token.fab");
    fs::write(src.join("sheet.fab"), SHEET).expect("write sheet.fab");
    fs::write(src.join("other.fab"), OTHER).expect("write other.fab");
    fs::write(src.join("main.fab"), MAIN).expect("write main.fab");
    dir.to_path_buf()
}

#[test]
fn package_test_imported_size_class_field_projection_links() {
    let dir = crate::test_support::test_temp_dir("applied-size-field");
    let package_root = write_package(dir.as_ref());
    let config = Config::default().with_library_home(package_root.clone());
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &package_root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|diagnostics| panic!("analyze applied-size package: {diagnostics:?}"));
    let root_path = package_root.join("src").join("sheet.fab::test");
    let (root_id, _) = package
        .node_by_path(&root_path)
        .expect("sheet.fab::test is an analyzed node");
    let root_id = root_id.clone();
    let included = package.imports.local_closure(std::iter::once(&root_id));
    package.nodes.retain(|id, _| included.contains(id));
    package.entry = Some(root_id.clone());
    package.roots = vec![root_id];
    let mut functions = Vec::new();
    for unit in package.nodes.values() {
        if !unit.path.to_string_lossy().ends_with("::test") {
            continue;
        }
        for item in &unit.analysis.hir.items {
            if let HirItemKind::Function(function) = &item.kind
                && function.test.is_some()
            {
                functions.push((unit.path.clone(), item.def_id));
            }
        }
    }
    assert!(
        !functions.is_empty(),
        "expected at least one test-section case"
    );
    let scope = TestPackageScope::for_program(&package, functions);
    with_linked_test_package_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |validated, function_ids| {
            assert!(!function_ids.is_empty());
            #[cfg(feature = "interpreter")]
            let mut host = BufferHost::default();
            for function_id in function_ids.values() {
                assert!(
                    validated
                        .program()
                        .functions
                        .iter()
                        .any(|f| f.id == *function_id)
                );
                #[cfg(feature = "interpreter")]
                radix_mir_interpreter::run_function(validated, *function_id, &mut host)
                    .expect("applied-size test-case must execute on the test-link lane");
            }
        },
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "applied-size package must lower on the test-link lane: {:?}",
            diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.issue()))
                .collect::<Vec<_>>()
        )
    });
}

// --- Library-package shape: the test section self-imports its program section
// through the package namespace, and the class reaches it only through that
// section's exported function signatures.

const LIB_TOKEN: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
class Workspace<size D, size QD, size KVD, size F, size H, size C, size P> {
    mut tensor<f32, [D]> xn
    mut tensor<f32, [QD]> q
    mut tensor<f32, [KVD]> k
    let tensor<f32, [H, C]> hcdom
    let tensor<f32, [P, QD]> cpdom
    let tensor<f32, [QD]> qdom
    mut tensor<f32, [H, C]> sc
    mut tensor<f32, [P, QD]> cp
    mut tensor<f32, [D]> h1
    mut tensor<f32, [F]> gate
}
"#;

const LIB_SLICE: &str = r#"+++ toml
locale = "en"

+++ faber
import from "gradus:decode_token" let dt

@ public
fn layer<size D, size QD, size KVD, size F, size PD, size GD, size H, size C, size P>(mut dt.Workspace<D, QD, KVD, F, H, C, P> ws) → bool {
    let tensor<f32, [H, C]> hc ← ws.hcdom
    let tensor<f32, [P, QD]> cp ← ws.cpdom
    let tensor<f32, [QD]> q ← ws.q
    let tensor<f32, [KVD]> k ← ws.k
    let tensor<f32, [D]> xn ← ws.xn
    let tensor<f32, [H, C]> sc ← ws.sc
    let tensor<f32, [P, QD]> cpp ← ws.cp
    let tensor<f32, [D]> h1 ← ws.h1
    let tensor<f32, [F]> gate ← ws.gate
    return hc.length() ≽ 0 and cp.length() ≽ 0 and q.length() ≽ 0 and k.length() ≽ 0 and xn.length() ≽ 0 and sc.length() ≽ 0 and cpp.length() ≽ 0 and h1.length() ≽ 0 and gate.length() ≽ 0
}

@ public
fn run() → bool {
    mut tensor<f32, [64]> xn ← tf32[64] {}
    mut tensor<f32, [64]> q ← tf32[64] {}
    mut tensor<f32, [32]> k ← tf32[32] {}
    let tensor<f32, [2, 8]> hcdom ← tf32[2, 8] {}
    let tensor<f32, [2, 64]> cpdom ← tf32[2, 64] {}
    let tensor<f32, [64]> qdom ← tf32[64] {}
    mut tensor<f32, [2, 8]> sc ← tf32[2, 8] {}
    mut tensor<f32, [2, 64]> cp ← tf32[2, 64] {}
    mut tensor<f32, [64]> h1 ← tf32[64] {}
    mut tensor<f32, [64]> gate ← tf32[64] {}
    mut dt.Workspace<size 64, size 64, size 32, size 64, size 2, size 8, size 2> ws ← dt.Workspace<size 64, size 64, size 32, size 64, size 2, size 8, size 2> {
        xn = xn, q = q, k = k, hcdom = hcdom, cpdom = cpdom, qdom = qdom,
        sc = sc, cp = cp, h1 = h1, gate = gate
    }
    return layer<size 64, size 64, size 32, size 64, size 16, size 1, size 2, size 8, size 2>(mut ws)
}

+++ faber test
import from "gradus:decode_slice_a" let sa

test "library self-import size class field projection" {
    assert sa.run()
}
"#;

fn write_library_package(dir: &Path) -> PathBuf {
    let root = dir.join("gradus");
    let src = root.join("src");
    fs::create_dir_all(&src).expect("create library src");
    fs::write(
        root.join("faber.toml"),
        r#"
[package]
name = "gradus"
version = "0.1.0"
edition = "balbus"

[library]
provider = "gradus"

[paths]
source = "src"
library_home = ".."

[build]
kind = "lib"
targets = ["fhir"]
"#,
    )
    .expect("write library manifest");
    fs::write(src.join("decode_token.fab"), LIB_TOKEN).expect("write decode_token.fab");
    fs::write(src.join("decode_slice_a.fab"), LIB_SLICE).expect("write decode_slice_a.fab");
    root
}

// The library self-import route links the program section as a sibling while the
// test unit also imports that section through its package namespace. The merged
// type arena carries the imported `Workspace` nominal reached through the
// exported `layer` signature, and also compiler-owned builtin nominals that have
// no user field or parameter schema. The merge-boundary check must require
// companion metadata for the imported class and still accept the builtins.
#[test]
fn library_self_import_size_class_field_projection_links() {
    let dir = crate::test_support::test_temp_dir("gradus-self-import-size-field");
    let package_root = write_library_package(dir.as_ref());
    let config = Config::default().with_library_home(dir.as_ref().to_path_buf());
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &package_root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|diagnostics| panic!("analyze library package: {diagnostics:?}"));
    let root_path = package_root.join("src").join("decode_slice_a.fab::test");
    let (root_id, _) = package
        .node_by_path(&root_path)
        .expect("decode_slice_a.fab::test is an analyzed node");
    let root_id = root_id.clone();
    let included = package.imports.local_closure(std::iter::once(&root_id));
    package.nodes.retain(|id, _| included.contains(id));
    package.entry = Some(root_id.clone());
    package.roots = vec![root_id];
    let mut functions = Vec::new();
    for unit in package.nodes.values() {
        if !unit.path.to_string_lossy().ends_with("::test") {
            continue;
        }
        for item in &unit.analysis.hir.items {
            if let HirItemKind::Function(function) = &item.kind
                && function.test.is_some()
            {
                functions.push((unit.path.clone(), item.def_id));
            }
        }
    }
    assert!(
        !functions.is_empty(),
        "expected at least one test-section case"
    );
    let scope = TestPackageScope::for_program(&package, functions);
    with_linked_test_package_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |validated, function_ids| {
            assert!(!function_ids.is_empty());
            #[cfg(feature = "interpreter")]
            let mut host = BufferHost::default();
            for function_id in function_ids.values() {
                assert!(
                    validated
                        .program()
                        .functions
                        .iter()
                        .any(|f| f.id == *function_id)
                );
                #[cfg(feature = "interpreter")]
                radix_mir_interpreter::run_function(validated, *function_id, &mut host)
                    .expect("library self-import test-case must execute on the test-link lane");
            }
        },
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "library self-import package must lower on the test-link lane: {:?}",
            diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.issue()))
                .collect::<Vec<_>>()
        )
    });
}
