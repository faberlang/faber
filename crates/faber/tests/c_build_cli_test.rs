//! Subprocess checks for the C package build boundary (`faber build --target
//! c` and the single-file `faber emit -t c` route it must not capture).
//!
//! The build test runs the real binary on the two-file package (an entry that
//! imports a sibling) and compares the linked binary's stdout with the
//! package-MIR runner's — the C target's own parity law, proven end to end
//! through the CLI. Emission keeps its single-file route: an importing file
//! keeps the leaf's named import refusal, never the package lane's refusal.
//!
//! The build test needs a C compiler on PATH (`cc`, `gcc` or `clang`, the
//! build's own probe order) and skips cleanly — with a printed note — on a
//! host without one. The emit and `targets` checks compile nothing and run
//! everywhere.
#![cfg(feature = "hir-c")]

use radix::module::diagnostics::DiagnosticId;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

fn temp_dir(label: &str) -> TempDir {
    TempDir::new("faber-c-build-cli", label)
}

fn run_faber(args: &[&str]) -> (String, String, Option<i32>) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn faber");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
    )
}

/// The first C compiler on PATH, mirroring the build's probe order.
fn host_c_compiler() -> Option<&'static str> {
    ["cc", "gcc", "clang"]
        .iter()
        .find(|tool| {
            Command::new(tool)
                .arg("--version")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok()
        })
        .copied()
}

/// The need's two-file package: `src/util.fab` exports `double`, `src/main.fab`
/// imports it as `u` and calls it from the entry.
fn write_two_file_package(dir: &Path) -> String {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "c-two-file"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write manifest");
    fs::write(
        src.join("util.fab"),
        "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
    )
    .expect("write util.fab");
    fs::write(
        src.join("main.fab"),
        "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
    )
    .expect("write main.fab");
    src.join("main.fab").display().to_string()
}

#[cfg(feature = "interpreter")]
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn two_file_c_build_output_matches_the_runner() {
    if host_c_compiler().is_none() {
        eprintln!(
            "skip: two_file_c_build_output_matches_the_runner needs a C compiler \
             (cc, gcc or clang) on PATH and this host has none"
        );
        return;
    }
    let dir = temp_dir("two-file-parity");
    let entry = write_two_file_package(&dir);
    let out = dir.join("out").display().to_string();

    let (stdout, stderr, status) = run_faber(&["build", "-t", "c", &entry, "--out-dir", &out]);
    assert!(
        status == Some(0),
        "faber build -t c failed:\n{stdout}{stderr}"
    );
    let binary = stdout.trim_end().to_owned();
    assert!(
        Path::new(&binary).is_file(),
        "build printed its artifact: {binary}"
    );

    let built = Command::new(&binary)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run built binary");
    assert!(
        built.status.success(),
        "built binary failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );

    let (run_stdout, run_stderr, run_status) =
        run_faber(&["run", "--device", "interpreter", &entry]);
    assert!(run_status == Some(0), "faber run failed:\n{run_stderr}");
    assert_eq!(
        String::from_utf8_lossy(&built.stdout),
        run_stdout,
        "the C binary's output must match the runner"
    );
}

#[test]
fn targets_reports_c_package_capability() {
    let (stdout, stderr, status) = run_faber(&["targets"]);
    assert!(status == Some(0), "faber targets failed:\n{stderr}");
    let row = stdout
        .lines()
        .find(|line| line.starts_with("c "))
        .expect("the c target is a discoverable row");
    assert!(row.contains(" available=yes "), "c row: {row}");
    assert!(row.contains(" package=yes "), "c row: {row}");
}

#[test]
fn single_file_emit_keeps_the_c_import_refusal() {
    let dir = temp_dir("emit-preservation");
    write_two_file_package(&dir);
    let lone_import = dir.join("lone.fab");
    // The import alone, no manifest: the shape the build-only routing widens.
    fs::write(
        &lone_import,
        "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
    )
    .expect("write lone.fab");
    let lone = lone_import.display().to_string();

    let result = radix::services::compile_cli_input(
        std::slice::from_ref(&lone),
        false,
        radix::module::codegen::Target::HirC,
    );
    assert!(
        result.output.is_none(),
        "the C import refusal emits no output"
    );
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet))
        .expect("the refusal is a code-generation diagnostic");
    for (name, value) in [
        ("issue", "c_target_unsupported_not_yet"),
        ("construct", "import (library modules)"),
        ("target", "c"),
    ] {
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == name && arg.value == value),
            "missing structured argument {name}={value}: {diagnostic:#?}"
        );
    }

    let (stdout, stderr, status) = run_faber(&["emit", "-t", "c", &lone]);
    assert_ne!(
        status,
        Some(0),
        "the import refusal must fail emit: {stdout}"
    );
    assert!(
        stdout.is_empty(),
        "a refused emit writes no output to stdout"
    );
    assert!(!stderr.is_empty(), "the refusal is reported on stderr");

    // A file without imports still emits C through the single-file route.
    let plain = dir.join("plain.fab");
    fs::write(&plain, "main {\n    print 1\n}\n").expect("write plain.fab");
    let plain = plain.display().to_string();
    let (stdout, stderr, status) = run_faber(&["emit", "-t", "c", &plain]);
    assert!(status == Some(0), "plain emit failed:\n{stdout}{stderr}");
    assert!(stdout.contains("#include \"faber.h\""), "{stdout}");
}
