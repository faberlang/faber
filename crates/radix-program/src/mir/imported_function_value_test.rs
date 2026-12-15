//! Imported top-level functions remain first-class callable values after package MIR linking.

use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};
use super::*;

const UTIL: &str = r#"@ public
fn report(string line) → void {
    print line
}
"#;

const MAIN: &str = r#"import from "./util" const report
import from "./util" util

fn run((string) → void sink) → void {
    sink("hello")
}

main {
    run(report)
    run(util.report)
}
"#;

#[test]
fn selective_and_namespace_imported_functions_can_be_values() {
    let dir = crate::test_support::test_temp_dir("imported-function-value");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "imported-function-value"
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
    fs::write(src.join("util.fab"), UTIL).expect("write util.fab");
    let entry = src.join("main.fab");
    fs::write(&entry, MAIN).expect("write main.fab");

    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["hello", "hello"]);
}

#[test]
fn zero_argument_sibling_function_value_lowers() {
    let dir = crate::test_support::test_temp_dir("imported-zero-argument-function-value");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "imported-zero-argument-function-value"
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
    fs::write(
        src.join("util.fab"),
        r#"@ public
fn report() → void {
    print "hello"
}
"#,
    )
    .expect("write util.fab");
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"import from "./util" util

fn run(() → void sink) → void {
    sink()
}

main {
    run(util.report)
}
"#,
    )
    .expect("write main.fab");

    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["hello"]);
}
