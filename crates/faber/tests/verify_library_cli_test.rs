//! Subprocess coverage for `faber library verify`: a fixture WGSL library package must verify through dot, relative, and bare manifest paths.

use std::fs;
use std::process::Command;

fn write_wgsl_library(root: &std::path::Path) {
    fs::create_dir_all(root.join("src")).expect("create source directory");
    fs::create_dir_all(root.join("bindings")).expect("create binding directory");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "fixture"

[library]
provider = "fixture"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["wgsl-text"]

[target.wgsl-text]
bindings = "bindings/wgsl.toml"
"#,
    )
    .expect("write package manifest");
    fs::write(
        root.join("src/api.fab"),
        "@ public
fn lucis(f32 value) → f32
",
    )
    .expect("write Faber source");
    fs::write(
        root.join("bindings/wgsl.toml"),
        r#"[functions."fixture:api.lucis"]
symbol = "zq_lucis"
opener = "f32"
result = "f32"
"#,
    )
    .expect("write binding manifest");
}

#[test]
fn verify_library_accepts_dot_and_relative_manifest_paths() {
    let root = tempfile::tempdir().expect("create temp root");
    write_wgsl_library(root.path());

    for args in [
        vec!["library", "verify", "--target", "wgsl-text"],
        vec!["library", "verify", ".", "--target", "wgsl-text"],
        vec!["library", "verify", "./faber.toml", "--target", "wgsl-text"],
        vec!["library", "verify", "faber.toml", "--target", "wgsl-text"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .args(&args)
            .current_dir(root.path())
            .output()
            .expect("run faber library verify");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "library verify `{args:?}` failed:\nstdout: {stdout}\nstderr: {stderr}"
        );
        assert!(
            stdout.contains("ok: verified 1 declarations and 1 bindings for target wgsl-text"),
            "unexpected stdout for `{args:?}`: {stdout}"
        );
    }
}
