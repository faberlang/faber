//! CLI regressions for formatting exported device-kernel declaration modules.
#![cfg(feature = "hir-faber")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const KERNELS: &str = r#"@ kernel
@ public
fn add<size M, size N>(tensor<f32, [M, N]> a, tensor<f32, [M, N]> b) → tensor<f32, [M, N]> {
    return a + b
}

@ kernel
@ public
fn subtract<size M, size N>(tensor<f32, [M, N]> a, tensor<f32, [M, N]> b) → tensor<f32, [M, N]> {
    return a - b
}
"#;

fn package_at(root: &Path, locale: &str, kernel_source: &str) -> (PathBuf, PathBuf) {
    let package = root.join("package");
    let source_dir = package.join("src");
    fs::create_dir_all(&source_dir).expect("create package source directory");
    let manifest = format!(
        r#"[package]
name = "format-kernel-modules"
version = "0.1.0"
edition = "balbus"

[library]
provider = "formatkernels"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["fhir"]

[locale]
locale = "{locale}"
"#
    );
    fs::write(package.join("faber.toml"), manifest).expect("write package manifest");
    let kernels = source_dir.join("kernels.fab");
    fs::write(&kernels, kernel_source).expect("write kernel module");
    (package, kernels)
}

fn run_faber(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(args)
        .output()
        .expect("run faber")
}

#[test]
fn format_package_formats_public_kernel_module_per_file_and_as_a_package() {
    let root = TempDir::new("faber-format", "kernel-module-package");
    let (package, kernels) = package_at(&root, "en", KERNELS);

    let path = kernels.to_str().expect("utf8 kernel path");
    let per_file = run_faber(&["format", "--stdout", path]);
    assert!(
        per_file.status.success(),
        "per-file format must accept exported generic kernels:\n{}",
        String::from_utf8_lossy(&per_file.stderr)
    );
    let formatted = String::from_utf8(per_file.stdout).expect("formatted output is utf8");
    assert_eq!(
        formatted.matches("@ kernel").count(),
        2,
        "both kernel annotations survive:\n{formatted}"
    );
    assert_eq!(
        formatted.matches("@ public").count(),
        2,
        "both export annotations survive:\n{formatted}"
    );
    assert!(
        formatted.contains("fn add"),
        "the package's English locale survives:\n{formatted}"
    );

    let package_path = package.to_str().expect("utf8 package path");
    let whole_package = run_faber(&["format", "--write", package_path]);
    assert!(
        whole_package.status.success(),
        "whole-package format must accept exported generic kernels:\n{}",
        String::from_utf8_lossy(&whole_package.stderr)
    );
    let written = fs::read_to_string(&kernels).expect("read formatted kernel module");
    assert_eq!(written, formatted, "per-file and package output agree");
    assert_eq!(
        written.matches("@ kernel").count(),
        2,
        "package format preserves kernels"
    );
    assert_eq!(
        written.matches("@ public").count(),
        2,
        "package format preserves exports"
    );

    let second_pass = run_faber(&["format", "--write", package_path]);
    assert!(
        second_pass.status.success(),
        "second whole-package format must succeed:\n{}",
        String::from_utf8_lossy(&second_pass.stderr)
    );
    assert!(
        String::from_utf8_lossy(&second_pass.stdout).contains("formatted 0 of 1 files"),
        "whole-package formatting must reach a fixed point:\n{}",
        String::from_utf8_lossy(&second_pass.stdout)
    );

    let latin_root = TempDir::new("faber-format", "kernel-module-latin-package");
    let latin_source = r#"@ nucleum
@ publica
functio identity<magnitudo N>(tensor<f32, [N]> value) → tensor<f32, [N]> {
    redde value
}
"#;
    let (_latin_package, latin_kernels) = package_at(&latin_root, "la", latin_source);
    let latin_output = run_faber(&[
        "format",
        "--stdout",
        latin_kernels.to_str().expect("utf8 Latin kernel path"),
    ]);
    assert!(
        latin_output.status.success(),
        "per-file format must admit an exported Latin generic kernel:\n{}",
        String::from_utf8_lossy(&latin_output.stderr)
    );
    let latin_formatted = String::from_utf8(latin_output.stdout).expect("Latin output is utf8");
    for preserved in ["@ nucleum", "@ publica", "functio identity", "redde value"] {
        assert!(
            latin_formatted.contains(preserved),
            "Latin format must preserve {preserved:?}:\n{latin_formatted}"
        );
    }
}

#[test]
fn format_still_refuses_orphaned_and_malformed_kernel_modules() {
    let root = TempDir::new("faber-format", "kernel-module-invalid");
    let orphan = r#"@ kernel
@ private
fn orphan<size M, size N>(tensor<f32, [M, N]> a, tensor<f32, [M, N]> b) → tensor<f32, [M, N]> {
    return a + b
}
"#;
    let (_package, orphan_path) = package_at(&root, "en", orphan);
    let orphan_output = run_faber(&[
        "format",
        "--stdout",
        orphan_path.to_str().expect("utf8 orphan path"),
    ]);
    let orphan_stderr = String::from_utf8_lossy(&orphan_output.stderr);
    assert!(
        !orphan_output.status.success(),
        "an unexported orphan must remain refused"
    );
    assert!(
        orphan_stderr.contains("ADM001:nucleum_orphaned_annotation"),
        "the orphan refusal must keep its diagnostic identity:\n{orphan_stderr}"
    );

    let malformed = r#"@ kernel
@ public
fn broken<size M, size N>(tensor<f32, [M, N]> a, tensor<f32, [M, N]> b) → tensor<f32, [M, N]> {
    return a + b
"#;
    let malformed_root = TempDir::new("faber-format", "kernel-module-malformed");
    let (_package, malformed_path) = package_at(&malformed_root, "en", malformed);
    let malformed_output = run_faber(&[
        "format",
        "--stdout",
        malformed_path.to_str().expect("utf8 malformed path"),
    ]);
    let malformed_stderr = String::from_utf8_lossy(&malformed_output.stderr);
    assert!(
        !malformed_output.status.success(),
        "an exported but malformed kernel declaration must remain refused"
    );
    assert!(
        malformed_output.stdout.is_empty(),
        "malformed source produces no formatted text"
    );
    assert!(
        malformed_stderr.contains("PARSE"),
        "the malformed source must retain a parse diagnostic:\n{malformed_stderr}"
    );
}
