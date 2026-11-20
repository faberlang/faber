//! Runner/native parity for mutable package state crossing recoverable exits.
//!
//! The LLVM host toolchain is required: a successful source build alone cannot
//! prove that a handler sees mutations made by a failing sibling function.

#![cfg(all(feature = "mir-llvm", feature = "run"))]

use std::fs;
use std::process::{Command, Output, Stdio};

fn output(command: &mut Command) -> Output {
    command
        .stdin(Stdio::null())
        .output()
        .expect("spawn parity subprocess")
}

#[cfg(feature = "interpreter")]
#[test]
#[ignore = "toolchain test: spawns clang, llvm-as; run with scripta/toolchain-tests"]
fn llvm_host_failable_mut_state_matches_runner() {
    let dir = tempfile::tempdir().expect("scratch");
    let package = dir.path().join("package");
    fs::create_dir(&package).expect("package root");
    for (name, text) in [
        (
            "faber.toml",
            include_str!("fixtures/failable-mut-state/faber.toml"),
        ),
        (
            "state.fab",
            include_str!("fixtures/failable-mut-state/state.fab"),
        ),
        (
            "main.fab",
            include_str!("fixtures/failable-mut-state/main.fab"),
        ),
    ] {
        fs::write(package.join(name), text).expect("write fixture");
    }
    let expected = radix::module::driver::stream_section_text(
        include_str!("fixtures/failable-mut-state/main.fab"),
        radix::module::driver::SectionStream::Stdout,
    )
    .expect("the entry carries a +++ stdout section")
    .into_bytes();
    let runner = output(
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["run", "--device", "interpreter"])
            .arg(&package)
            .current_dir(dir.path()),
    );
    assert!(runner.status.success(), "runner failed: {runner:?}");
    assert_eq!(runner.stdout, expected, "runner stdout");
    assert_eq!(
        runner.stderr, b"engine: interpreter\n",
        "the explicit route receipt is separate from the program's empty stderr"
    );

    let build = output(
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["build", "-t", "llvm-host", "--out-dir"])
            .arg(dir.path().join("native"))
            .arg(&package)
            .current_dir(dir.path()),
    );
    assert!(build.status.success(), "LLVM build failed: {build:?}");
    let binary = String::from_utf8(build.stdout).expect("UTF-8 artifact path");
    let native = output(Command::new(binary.trim_end()).current_dir(dir.path()));
    assert!(native.status.success(), "LLVM execution failed: {native:?}");
    assert_eq!(native.stdout, expected, "LLVM stdout");
    assert_eq!(native.stdout, runner.stdout, "native/runner parity");
    assert!(native.stderr.is_empty(), "{native:?}");
}
