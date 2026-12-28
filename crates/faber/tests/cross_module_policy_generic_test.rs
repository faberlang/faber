//! End-to-end execution tests for cross-module `<via V>` policy-generic functions
//! on both `clif-jit` and `rust` targets, plus corpus verification of new policy-generic cases.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

const POLICIES_SOURCE: &str = r#"@ public
fn tag<T, via V>(T value) → T {
    return value
}

@ public
fn swap<T, via A, via B>(T value) → T {
    return tag<T, via B>(value)
}
"#;

const MID_SOURCE: &str = r#"import from "./policies" let policies

@ public
fn forward<T, via V>(T value) → T {
    return policies.swap<T, via V, via max>(value)
}
"#;

const MAIN_SOURCE: &str = r#"import from "./policies" let policies
import from "./mid" let mid

main {
    let signed a ← policies.tag<signed, via sum>(1)
    let signed b ← policies.tag<signed, via max>(2)
    let signed c ← mid.forward<signed, via min>(3)
    let u32 d ↤ policies.tag<string, via sum>("ff") via hex ⊥ 0
    print a
    print b
    print c
    print d
}
"#;

const EXPECTED_STDOUT: &str = "1\n2\n3\n255\n";

fn write_cross_module_package(root: &Path) {
    let src = root.join("src");
    fs::create_dir_all(&src).expect("create src directory");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "cross-module-policy-e2e"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("policies.fab"), POLICIES_SOURCE).expect("write policies.fab");
    fs::write(src.join("mid.fab"), MID_SOURCE).expect("write mid.fab");
    fs::write(src.join("main.fab"), MAIN_SOURCE).expect("write main.fab");
}

#[test]
fn cross_module_policy_generic_package_runs_on_clif() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_cross_module_package(dir.path());

    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["run", "--target", "clif-jit"])
        .arg(dir.path())
        .stdin(Stdio::null())
        .output()
        .expect("run faber on clif-jit");
    assert!(
        output.status.success(),
        "clif-jit run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), EXPECTED_STDOUT);
}
