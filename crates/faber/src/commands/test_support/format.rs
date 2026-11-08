//! CLI-spawning test helpers for tests that also run with `hir-faber` disabled.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// Resolve a fresh `faber` binary for CLI-spawning tests.
pub(crate) fn faber_binary() -> PathBuf {
    if let Ok(path) = std::env::var("CARGO_BIN_EXE_faber") {
        return PathBuf::from(path);
    }
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BUILT.get_or_init(build_faber_binary).clone()
}

fn build_faber_binary() -> PathBuf {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = Command::new(cargo)
        .args(["build", "--quiet", "-p", "faber", "--bin", "faber"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .expect("spawn `cargo build -p faber --bin faber`");
    assert!(
        status.success(),
        "`cargo build -p faber --bin faber` failed; CLI-spawning tests need a fresh binary"
    );

    let exe = std::env::current_exe().expect("current test executable");
    let profile_dir = exe
        .parent()
        .and_then(|deps| deps.parent())
        .expect("test executable lives under <target>/<profile>/deps");
    let binary = profile_dir.join(if cfg!(windows) { "faber.exe" } else { "faber" });
    assert!(
        binary.is_file(),
        "built faber binary not found at {}",
        binary.display()
    );
    binary
}

/// Run `faber` with optional stdin and capture all process output.
pub(crate) fn run_faber_capture(args: &[&str], stdin: Option<&str>) -> std::process::Output {
    let mut child = Command::new(faber_binary())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber");
    let mut pipe = child.stdin.take().expect("stdin");
    if let Some(text) = stdin {
        pipe.write_all(text.as_bytes()).expect("write stdin");
    }
    drop(pipe);
    child.wait_with_output().expect("wait for faber")
}
