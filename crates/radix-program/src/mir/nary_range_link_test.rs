//! Nested-range package paths retain the stage-1 named refusal until nested
//! lowering is implemented in its later part.

use super::*;
use crate::mir::{run_package_mir, with_interpreted_lowered_package_mir};
use radix_mir_runner::BufferHost;
use radix_module::driver::Config;
use std::fs;

const RANGE_UTIL: &str = "@ public\nfn row_max() → int {\n    return 2\n}\n\n@ public\nfn col_max() → int {\n    return 3\n}\n\n@ public\nfn emit_cell(int v) → int {\n    return v\n}\n";

const RANGE_MAIN: &str = "import from \"./util\" * as utilModule\n\nmain {\n    for range 0‥utilModule.row_max(), range 0‥utilModule.col_max() let i, j {\n        print utilModule.emit_cell(i * 10 + j)\n    }\n}\n";

fn write_range_product_package(dir: &Path, label: &str) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        format!(
            r#"
[package]
name = "{label}"
version = "1.0.0"
edition = "2026"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#
        ),
    )
    .expect("write faber.toml");
    fs::write(src.join("util.fab"), RANGE_UTIL).expect("write util.fab");
    fs::write(src.join("main.fab"), RANGE_MAIN).expect("write main.fab");
    src.join("main.fab")
}

fn assert_nested_clause_refusal(diagnostics: &[radix_module::Diagnostic]) {
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.issue() == Some("itera_nested_clause_unsupported")),
        "expected the named nested-clause refusal, got {diagnostics:?}"
    );
}

#[test]
fn package_link_keeps_nested_range_clause_refusal_named() {
    let dir = crate::test_support::test_temp_dir("nary-range-link");
    let entry = write_range_product_package(dir.as_ref(), "nary-range-link");
    let config = Config::default();

    let diagnostics = with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| (),
    )
    .expect_err("nested range clause must remain refused before package MIR linking");
    assert_nested_clause_refusal(&diagnostics);
}

#[test]
fn package_run_keeps_nested_range_clause_refusal_named() {
    let dir = crate::test_support::test_temp_dir("nary-range-run");
    let entry = write_range_product_package(dir.as_ref(), "nary-range-run");
    let config = Config::default();
    let mut host = BufferHost::default();
    let diagnostics = run_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect_err("nested range clause must remain refused before execution");
    assert_nested_clause_refusal(&diagnostics);
}
