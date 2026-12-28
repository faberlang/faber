//! Integration tests for `faber debug hir --load <file.fab>`.
//!
//! Only IR-only portable HIR documents are admitted: malformed payloads,
//! old schemas, and binary data must fail as input data, not as source code.

#![cfg(feature = "hir-fhir")]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Cargo-managed temp root for scratch files: `<target-dir>/tmp/`.
///
/// Prefers `CARGO_TARGET_TMPDIR` when cargo sets it, otherwise derives
/// `<target-dir>/tmp` from the running test binary's path. Refuses to fall
/// back to the system temp dir (leaked `/tmp` test files have filled operator
/// disk before).
fn managed_temp_root() -> PathBuf {
    let root = if let Some(dir) = std::env::var_os("CARGO_TARGET_TMPDIR") {
        PathBuf::from(dir)
    } else if let Ok(exe) = std::env::current_exe() {
        // <target-dir>/<profile>/deps/<crate>-<hash> → <target-dir>/tmp
        let under_deps_dir = exe
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|name| name.to_str())
            .is_some_and(|name| matches!(name, "deps" | "examples" | "benches"));
        if under_deps_dir {
            if let Some(target) = exe.parent().and_then(Path::parent).and_then(Path::parent) {
                target.join("tmp")
            } else {
                panic!(
                    "managed_temp_root: cannot walk up to the target dir from {}",
                    exe.display()
                );
            }
        } else {
            panic!(
                "managed_temp_root: test binary {} is not running from \
                 target/<profile>/deps|examples|benches",
                exe.display()
            );
        }
    } else {
        panic!("managed_temp_root: cannot resolve the test binary path");
    };
    std::fs::create_dir_all(&root).expect("create cargo-managed temp root");
    root
}

/// Path to the compiled `radix` binary, set by cargo's integration test
/// harness via `CARGO_BIN_EXE_faber-bare`.
fn faber_binary() -> String {
    std::env::var("CARGO_BIN_EXE_faber-bare")
        .unwrap_or_else(|_| panic!("CARGO_BIN_EXE_faber-bare not set; run with `cargo test`"))
}

/// Helper: run `faber debug hir --load <path>` and return (stdout, stderr, `exit_code`).
fn run_hir_load(path: &str) -> (String, String, Option<i32>) {
    let bin = faber_binary();
    let output = Command::new(&bin)
        .args(["debug", "hir", "--load", path])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {bin}: {e}"));

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let code = output.status.code();
    (stdout, stderr, code)
}

fn error_identity(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        line.strip_prefix("Error: error[")?
            .split_once(']')
            .map(|(identity, _)| identity)
    })
}

#[test]
fn cmd_hir_load_malformed_payload() {
    let path = managed_temp_root().join("hir-load-malformed.fab");
    std::fs::write(&path, "+++ sexp hir\n(not-an-artifact)\n").expect("write malformed payload");

    let (stdout, stderr, code) = run_hir_load(path.to_str().expect("valid utf-8 path"));
    assert!(stdout.is_empty());
    assert_eq!(error_identity(&stderr), Some("E0458"), "{stderr}");
    assert_eq!(code, Some(65));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn cmd_hir_load_nonexistent_file() {
    let path = managed_temp_root().join("does-not-exist-42.fab");
    let (_stdout, stderr, code) = run_hir_load(path.to_str().expect("valid utf-8 path"));

    assert!(
        stderr.contains("Error: cannot read"),
        "expected 'Error: cannot read' in stderr, got: {stderr}"
    );
    assert_eq!(code, Some(66), "expected exit code 66 (EX_NOINPUT)");
}

/// A genuine artifact with an old text schema exercises the version check.
#[test]
fn cmd_hir_load_obsolete_schema_rejected() {
    let name = "schema-input.fab";
    let config = radix::Config::default().with_dev_locale_root();
    use radix_sexp::sexp::{self, Sexp};
    let document = radix::services::emit_portable_hir_document(&config, name, "main { print 1 }\n")
        .expect("emit fixture")
        .text;
    let split = radix::module::driver::split_frontmatter(&document).expect("split document");
    let payload = split.hir_section().expect("HIR section").content;
    let mut artifact = sexp::parse(payload).expect("parse payload");
    let Sexp::List(fields) = &mut artifact else {
        panic!("artifact envelope")
    };
    let Sexp::List(header) = &mut fields[1] else {
        panic!("artifact header")
    };
    header[1] = Sexp::Uint(1);
    let payload = artifact.to_string_pretty();
    let path = managed_temp_root().join("schema-v1.hir.fab");
    std::fs::write(&path, format!("+++ sexp hir\n{payload}\n")).expect("write artifact");

    let (stdout, stderr, code) = run_hir_load(path.to_str().expect("valid utf-8 path"));
    assert!(stdout.is_empty());
    assert_eq!(error_identity(&stderr), Some("E0458"), "{stderr}");
    assert_eq!(code, Some(65));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn cmd_hir_load_binary_input() {
    // Write arbitrary binary data (not valid postcard) to a temp file under
    // the cargo-managed temp root.
    let path = managed_temp_root().join("hir-load-binary.fab");
    {
        let mut f = std::fs::File::create(&path).expect("create temp file");
        f.write_all(&[0x00, 0x01, 0x02, 0x03, 0xFF, 0xFE, 0xFD, 0xFC])
            .expect("write");
    }

    let (_stdout, stderr, code) = run_hir_load(path.to_str().expect("valid utf-8 path"));

    assert!(stderr.starts_with("Error:"), "{stderr}");
    assert_eq!(code, Some(65), "expected exit code 65 (EX_DATAERR)");

    let _ = std::fs::remove_file(&path);
}
