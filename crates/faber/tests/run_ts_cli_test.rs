//! `faber run --target ts` on a `@ cli` package forwards program arguments,
//! streams and the declared exit status through the product build.
//!
//! The test needs `tsc` and `node`; it is ignored out of the normal run and
//! skips when either tool is absent, like the other TypeScript toolchain tests.

#![cfg(feature = "hir-ts")]

use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn write_cli_package() -> tempfile::TempDir {
    let package = tempfile::tempdir().expect("scratch package");
    fs::create_dir_all(package.path().join("src")).expect("create src");
    fs::write(
        package.path().join("faber.toml"),
        r#"[package]
name = "cli-test"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        package.path().join("src/main.fab"),
        r#"@ cli "cli-test"
@ option { binding = verbose, short = "v", long = "verbose", type = bool }
@ operand { type = int, binding = code }
@ operand { rest = true, type = string, binding = names }
main args args exit args.code {
    print args.verbose
    print args.code
    print args.names
}
"#,
    )
    .expect("write CLI entry");
    package
}

fn run_ts(package: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--target", "ts"])
        .arg(package)
        .arg("--")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber run --target ts")
}

#[test]
#[ignore = "toolchain test: spawns tsc and node; run with --features hir-ts"]
fn run_ts_forwards_cli_arguments_streams_and_exit_status() {
    if !tool_available("tsc") || !tool_available("node") {
        eprintln!("tsc or node not found on PATH; skipping TypeScript CLI run test");
        return;
    }
    let package = write_cli_package();

    // Arguments reach the parser and the declared exit code comes back.
    let run = run_ts(package.path(), &["--verbose", "7", "alpha", "beta"]);
    assert_eq!(
        run.status.code(),
        Some(7),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8(run.stdout).expect("utf8 stdout");
    assert_eq!(stdout, "true\n7\n[\"alpha\", \"beta\"]\n", "{stdout}");

    // Help goes to stdout with status 0 and leaves stderr empty.
    let run = run_ts(package.path(), &["--help"]);
    assert_eq!(run.status.code(), Some(0));
    let stdout = String::from_utf8(run.stdout).expect("utf8 stdout");
    assert!(stdout.contains("Usage: cli-test"), "{stdout}");
    assert!(
        stdout.contains("  -h, --help              Print help"),
        "{stdout}"
    );
    let stderr = String::from_utf8(run.stderr).expect("utf8 stderr");
    assert!(
        !stderr.contains("error:"),
        "help must not report an error: {stderr}"
    );

    // A bad option reports the parse error on stderr with status 2.
    let run = run_ts(package.path(), &["--nope"]);
    assert_eq!(run.status.code(), Some(2));
    let stderr = String::from_utf8(run.stderr).expect("utf8 stderr");
    assert!(
        stderr.contains("error: unknown option '--nope'"),
        "{stderr}"
    );
}
