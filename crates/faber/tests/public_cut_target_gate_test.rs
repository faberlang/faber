//! Public-cut target gate: run with `cargo test -p faber --no-default-features --features hir-faber,hir-fhir,mir-fmir,runner --test integration public_cut_target_gate_test::`.
#![cfg(all(feature = "hir-faber", not(feature = "mir-metal")))]

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const SOURCE: &str = "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve, Munde!\"\n}\n";

fn write_source(dir: &TempDir) -> PathBuf {
    let path = dir.join("hello.fab");
    fs::write(&path, SOURCE).expect("write source");
    path
}

fn run_faber(args: &[&str], source: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .arg(source)
        .output()
        .expect("spawn faber")
}

fn assert_target_gated(args: &[&str]) {
    let dir = TempDir::new("faber-public-cut", "gate");
    let source = write_source(&dir);
    let output = run_faber(args, &source);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(output.status.code(), Some(0), "{args:?}: {stderr}");
    assert!(!stderr.is_empty(), "{args:?}: empty stderr");
    let identity = "E1746";
    assert!(
        stderr.contains(identity),
        "{args:?}: expected diagnostic identity {identity}, got {stderr}"
    );
    assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
}

fn assert_external_emitter_hint(args: &[&str], expected_hint: &str) {
    let dir = TempDir::new("faber-public-cut", "external");
    let empty_home = TempDir::new("faber-public-cut", "empty-home");
    let source = write_source(&dir);
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .arg(&source)
        .env("FABER_BARE_PLUGIN_DIR", &*empty_home)
        .env("HOME", &*empty_home)
        .env("PATH", "")
        .output()
        .expect("spawn faber");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(output.status.code(), Some(0), "{args:?}: {stderr}");
    assert!(stderr.contains(expected_hint), "{args:?}: {stderr}");
    assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
}

#[test]
fn build_rust_prompts_for_external_emitter() {
    assert_external_emitter_hint(
        &["build", "--target", "rust"],
        "faber library install @faberlang/faber-emit-rust",
    );
}

#[test]
fn build_python_prompts_for_external_emitter() {
    assert_external_emitter_hint(
        &["build", "--target", "python"],
        "faber library install @faberlang/faber-emit-python",
    );
}

#[test]
fn emit_python_prompts_for_external_emitter() {
    assert_external_emitter_hint(
        &["emit", "-t", "python"],
        "faber library install @faberlang/faber-emit-python",
    );
}

#[test]
fn emit_metal_text_is_gated() {
    assert_target_gated(&["emit", "-t", "metal"]);
}

#[test]
fn emit_go_prompts_for_external_emitter() {
    assert_external_emitter_hint(
        &["emit", "-t", "go"],
        "faber library install @faberlang/faber-emit-go",
    );
}

#[test]
fn emit_swift_prompts_for_external_emitter() {
    assert_external_emitter_hint(
        &["emit", "-t", "swift"],
        "faber library install @faberlang/faber-emit-swift",
    );
}

#[test]
fn emit_ts_prompts_for_external_emitter() {
    assert_external_emitter_hint(
        &["emit", "-t", "ts"],
        "faber library install @faberlang/faber-emit-ts",
    );
}

#[test]
fn emit_rust_prompts_for_external_emitter() {
    assert_external_emitter_hint(
        &["emit", "-t", "rust"],
        "faber library install @faberlang/faber-emit-rust",
    );
}

#[test]
fn targets_table_marks_private_targets_unavailable() {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .arg("targets")
        .output()
        .expect("spawn faber targets");
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    for name in ["python"] {
        let prefix = format!("{name} ");
        let row = stdout
            .lines()
            .find(|line| line.starts_with(&prefix))
            .unwrap_or_else(|| panic!("no `{name}` row in targets table:\n{stdout}"));
        assert!(row.contains("available=no"), "{row}");
    }
}

#[test]
fn emit_faber_still_succeeds() {
    let dir = TempDir::new("faber-public-cut", "faber");
    let source = write_source(&dir);
    let output = run_faber(&["emit", "-t", "faber"], &source);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
