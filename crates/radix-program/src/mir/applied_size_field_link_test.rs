//! Cross-module field projection on an imported multi-`size` generic class.
//!
//! A sibling module declares a class with several `size` parameters; another
//! module constructs it, and a test section projects its fields. The merged
//! `struct_type_params` entry and the projection's `Applied` argument list must
//! agree, or package MIR validation refuses the projection with a type argument
//! count mismatch.

use super::*;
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
edition = "2026"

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
            let mut host = BufferHost::default();
            for function_id in function_ids.values() {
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
                .map(|diag| (diag.code, diag.issue()))
                .collect::<Vec<_>>()
        )
    });
}
