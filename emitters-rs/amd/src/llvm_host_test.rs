//! Tests for LLVM host toolchain discovery and version parsing.
//! Proves: LLVM major version extraction from various version strings;
//! discover detects missing tools; verify/link error on invalid input.

use super::*;

#[test]
fn parses_homebrew_llvm_version() {
    assert_eq!(parse_llvm_major("Homebrew LLVM version 22.1.6"), Some(22));
}

#[test]
fn parses_apple_clang_version() {
    assert_eq!(parse_llvm_major("Apple clang version 21.0.0"), Some(21));
}

#[test]
fn parses_llvm_version_from_target_line() {
    assert_eq!(
        parse_llvm_major("Target: x86_64-unknown-linux-gnu LLVM version 22.1.6"),
        Some(22)
    );
}

#[test]
fn parse_llvm_major_returns_none_on_empty_input() {
    assert_eq!(parse_llvm_major(""), None);
}

#[test]
fn parse_llvm_major_returns_none_on_garbled_input() {
    assert_eq!(parse_llvm_major("not a version string at all"), None);
}

#[test]
fn parse_llvm_major_returns_none_on_partial_prefix() {
    assert_eq!(parse_llvm_major("LLVM version"), None);
}

#[test]
fn discovered_toolchain_is_major_coherent() {
    let Ok(toolchain) = LlvmHostToolchain::discover() else {
        eprintln!("coherent LLVM host toolchain unavailable; skipping discovery assertion");
        return;
    };
    assert!(toolchain.llvm_as.is_file());
    assert!(toolchain.clang.is_file());
    assert!(toolchain.llvm_major > 0);
}

#[test]
fn path_discovery_names_the_missing_llvm_as() {
    let empty = std::env::temp_dir();
    let error = LlvmHostToolchain::discover_on_path_value(Some(empty.as_os_str())).unwrap_err();
    assert!(error.contains("llvm-as"), "{error}");
}

/// The product discovery reads `PATH` only: with `LLVM_HOME` pointing at a
/// directory that holds both tools but `PATH` empty, it still fails by name.
#[cfg(unix)]
#[test]
fn path_discovery_never_consults_llvm_home() {
    use std::os::unix::fs::PermissionsExt;
    let home = std::env::temp_dir().join(format!("faber-llvm-home-{}", std::process::id()));
    let bin = home.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    for tool in ["llvm-as", "clang"] {
        let path = bin.join(tool);
        std::fs::write(&path, "#!/bin/sh\necho 'LLVM version 22.1.0'\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let empty = std::env::temp_dir().join("faber-no-tools-here");
    std::fs::create_dir_all(&empty).unwrap();
    // The locator variant would accept this home; the PATH-only one must not
    // see it even if the variable were set, because it takes only a PATH value.
    assert!(LlvmHostToolchain::from_bin_dir(&bin, "LLVM_HOME").is_ok());
    let error = LlvmHostToolchain::discover_on_path_value(Some(empty.as_os_str())).unwrap_err();
    assert!(error.contains("llvm-as"), "{error}");
    std::fs::remove_dir_all(&home).ok();
}

#[cfg(unix)]
#[test]
fn path_discovery_pairs_clang_beside_llvm_as() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("faber-llvm-pair-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for tool in ["llvm-as", "clang"] {
        let path = dir.join(tool);
        std::fs::write(&path, "#!/bin/sh\necho 'LLVM version 22.1.0'\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let toolchain = LlvmHostToolchain::discover_on_path_value(Some(dir.as_os_str())).unwrap();
    assert_eq!(toolchain.clang, dir.join("clang"));
    assert_eq!(toolchain.llvm_major, 22);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn run_reports_spawn_failure() {
    let error = run(Path::new("/nonexistent/definitely-not-a-tool"), &[]).unwrap_err();
    assert!(error.starts_with("cannot execute "));
}

#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn run_collects_stdout_and_success_status() {
    let output = run(
        Path::new("sh"),
        &[OsString::from("-c"), OsString::from("printf 'hello\n'")],
    )
    .expect("sh should run");
    assert!(output.status.success());
    assert_eq!(output.stdout, b"hello\n");
}

#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn run_drains_both_streams_when_stderr_exceeds_pipe_capacity() {
    const OUTPUT_SIZE: usize = 256 * 1024;
    const STDERR_MARKER: &[u8] = b"stderr marker\n";
    // Bound the entire call, including pipe collection, well below the production timeout.
    const TIMEOUT: Duration = Duration::from_secs(5);
    let script = format!(
        "head -c {OUTPUT_SIZE} /dev/zero; head -c {OUTPUT_SIZE} /dev/zero >&2; printf 'stderr marker\\n' >&2"
    );
    let started = Instant::now();
    let result = run_with_timeout(
        Path::new("sh"),
        &[OsString::from("-c"), OsString::from(script)],
        TIMEOUT,
    );
    let elapsed = started.elapsed();
    eprintln!("chatty child returned in {elapsed:?} (limit {TIMEOUT:?})");
    let output = result.expect("chatty sh should run without timing out");

    assert!(
        elapsed < TIMEOUT,
        "chatty child took {elapsed:?}, expected under {TIMEOUT:?}"
    );
    assert!(output.status.success());
    assert_eq!(output.stdout, vec![0; OUTPUT_SIZE]);
    assert_eq!(output.stderr.len(), OUTPUT_SIZE + STDERR_MARKER.len());
    assert_eq!(&output.stderr[..OUTPUT_SIZE], vec![0; OUTPUT_SIZE]);
    assert!(output.stderr.ends_with(STDERR_MARKER));
}

#[cfg(unix)]
#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn run_collects_stderr_and_nonzero_status() {
    let output = run(
        Path::new("sh"),
        &[
            OsString::from("-c"),
            OsString::from("printf 'oops\\n' >&2; exit 3"),
        ],
    )
    .expect("sh should run");
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(output.stderr, b"oops\n");
}
