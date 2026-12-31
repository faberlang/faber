//! CLI-spawning test helpers for tests that also run with `hir-faber` disabled.

use std::fmt::Debug;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn require_result<T, E: Debug>(result: Result<T, E>, context: &str) -> T {
    let error = result.as_ref().err();
    assert!(error.is_none(), "{context}: {error:?}");
    match result {
        Ok(value) => value,
        Err(_) => std::process::abort(),
    }
}

fn require_option<T>(value: Option<T>, context: &str) -> T {
    assert!(value.is_some(), "{context}");
    match value {
        Some(value) => value,
        None => std::process::abort(),
    }
}

/// Resolve a fresh `faber` binary for CLI-spawning tests.
pub(crate) fn faber_binary() -> PathBuf {
    if let Ok(path) = std::env::var("CARGO_BIN_EXE_faber-bare") {
        return PathBuf::from(path);
    }
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BUILT.get_or_init(build_faber_binary).clone()
}

fn build_faber_binary() -> PathBuf {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = require_result(
        Command::new(cargo)
            .args(["build", "--quiet", "-p", "faber", "--bin", "faber-bare"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .status(),
        "spawn `cargo build -p faber --bin faber-bare`",
    );
    assert!(
        status.success(),
        "`cargo build -p faber --bin faber-bare` failed; CLI-spawning tests need a fresh binary"
    );

    let exe = require_result(std::env::current_exe(), "current test executable");
    let profile_dir = require_option(
        exe.parent().and_then(|deps| deps.parent()),
        "test executable lives under <target>/<profile>/deps",
    );
    let binary = profile_dir.join(if cfg!(windows) {
        "faber-bare.exe"
    } else {
        "faber-bare"
    });
    assert!(
        binary.is_file(),
        "built faber binary not found at {}",
        binary.display()
    );
    binary
}

/// Run `faber` with optional stdin and capture all process output.
pub(crate) fn run_faber_capture(args: &[&str], stdin: Option<&str>) -> std::process::Output {
    let mut child = require_result(
        Command::new(faber_binary())
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn(),
        "spawn faber",
    );
    let mut pipe = require_option(child.stdin.take(), "stdin");
    if let Some(text) = stdin {
        require_result(pipe.write_all(text.as_bytes()), "write stdin");
    }
    drop(pipe);
    require_result(child.wait_with_output(), "wait for faber")
}
