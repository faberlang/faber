//! End-to-end execution tests for cross-module float-generic functions in packages
//! on both `clif` and `rust` targets (issue #2204).

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

const MATH_SOURCE: &str = r#"fn bump<float F>(F x) → F {
    return x + 0.5
}

@ public
fn scale<float F>(F x, F factor) → F {
    return x * factor
}

@ public
fn scale__f32(f32 x, f32 factor) → f32 {
    return 999.0
}

@ public
fn affine<float F>(F x, F factor) → F {
    return bump(scale(x, factor))
}
"#;

const MID_SOURCE: &str = r#"import from "./math" math

@ public
fn twice<float F>(F x) → F {
    return math.scale(x, 2.0)
}
"#;

const MAIN_SOURCE: &str = r#"import from "./math" math
import from "./math" const scale
import from "./mid" mid

main {
    let f32 a ← 1.5
    let f32 fa ← 2.0
    let f64 b ← 2.5
    let f64 fb ← 4.0
    print math.scale(a, fa)
    print math.scale__f32(a, fa)
    print math.scale(b, fb)
    print math.scale<f64>(1.5, 2.5)
    print math.affine(a, fa)
    print scale(a, fa)
    print scale(b, fb)
    print mid.twice(a)
    print mid.twice(b)
    print math.affine<f64>(b, fb)
    print mid.twice<f64>(b)
}
"#;

const EXPECTED_STDOUT: &str = "3.0\n999.0\n10.0\n3.75\n3.5\n3.0\n10.0\n3.0\n5.0\n10.5\n5.0\n";

fn write_cross_module_package(root: &Path) {
    let src = root.join("src");
    fs::create_dir_all(&src).expect("create src directory");
    fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "cross-module-float-e2e"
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
    fs::write(src.join("math.fab"), MATH_SOURCE).expect("write math.fab");
    fs::write(src.join("mid.fab"), MID_SOURCE).expect("write mid.fab");
    fs::write(src.join("main.fab"), MAIN_SOURCE).expect("write main.fab");
}

#[test]
fn cross_module_float_generic_package_runs_on_clif() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_cross_module_package(dir.path());

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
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

#[cfg(feature = "hir-rust")]
#[test]
fn cross_module_float_generic_package_emits_clean_rust() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_cross_module_package(dir.path());

    let emitted = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "--target", "rust"])
        .arg(dir.path())
        .stdin(Stdio::null())
        .output()
        .expect("emit rust package");
    assert!(
        emitted.status.success(),
        "rust emit failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&emitted.stdout),
        String::from_utf8_lossy(&emitted.stderr)
    );
    let code = String::from_utf8_lossy(&emitted.stdout);
    for expected in [
        "fn scale__f32(",
        "fn scale__f32__1(",
        "fn scale__f64(",
        "fn affine__f32(",
        "fn affine__f64(",
        "fn twice__f32(",
        "fn twice__f64(",
    ] {
        assert!(
            code.contains(expected),
            "expected `{expected}` in emitted Rust:\n{code}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns cargo, cc, rustc, rustfmt, xcrun; run with scripta/toolchain-tests"]
fn cross_module_float_generic_package_builds_and_runs_on_rust() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_cross_module_package(dir.path());

    let built = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["build", "--target", "rust", "--no-diagnostics"])
        .arg(dir.path())
        .stdin(Stdio::null())
        .output()
        .expect("build rust package");
    assert!(
        built.status.success(),
        "rust build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&built.stdout),
        String::from_utf8_lossy(&built.stderr)
    );
    let artifact = String::from_utf8(built.stdout).expect("artifact path UTF-8");
    let binary = Path::new(artifact.trim());
    assert!(binary.is_file(), "expected built binary at {artifact}");

    let ran = Command::new(binary)
        .stdin(Stdio::null())
        .output()
        .expect("run compiled rust binary");
    assert!(
        ran.status.success(),
        "rust binary exited nonzero:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ran.stdout),
        String::from_utf8_lossy(&ran.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&ran.stdout), EXPECTED_STDOUT);
}
