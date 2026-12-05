#![cfg(feature = "hir-fhir")]

//! Integration tests for FHIR emit → load CLI round-trip.
//!
//! UNIT-U3.4: Proves that `faber emit -t fhir` produces valid `.fhir`
//! artifacts that `load_fhir` accepts, and that the loaded unit produces
//! codegen output identical to the original. Also covers CLI error paths.
//!
//! `done_when` §1: round-trip test
//! `done_when` §2: CLI error path tests

#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-faber"
))]
use radix::module::codegen::{Target, generate_from_analyzed};
#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-faber"
))]
use radix::module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix::module::hir::artifact::load_fhir;
#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-faber"
))]
use radix::module::locale::{KeywordSurface, latin_locale_pack};
use std::path::{Path, PathBuf};
use std::process::Command;

// ── CLI binary path ──────────────────────────────────────────────────────

/// Path to the compiled `faber` binary, set by Cargo's integration-test harness via
/// `CARGO_BIN_EXE_faber`.
fn faber_binary() -> String {
    std::env::var("CARGO_BIN_EXE_faber")
        .unwrap_or_else(|_| panic!("CARGO_BIN_EXE_faber not set; run with `cargo test`"))
}

// ── Helpers ───────────────────────────────────────────────────────────────

/// Extract the code string from a codegen output for byte-for-byte comparison.
#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-faber"
))]
fn extract_code(output: &radix::module::Output) -> String {
    match output {
        radix::module::Output::Rust(o) => o.code.clone(),
        radix::module::Output::TypeScript(o) => o.code.clone(),
        radix::module::Output::Go(o) => o.code.clone(),
        radix::module::Output::Swift(o) => o.code.clone(),
        radix::module::Output::Faber(o) => o.code.clone(),
        _ => panic!("unexpected non-HIR target output variant"),
    }
}

// ── done_when §1: emit → load round-trip ─────────────────────────────────

/// Round-trip test: analyze hello-world.fab, serialize to FHIR, load, and
/// verify codegen output matches byte-for-byte across all HIR-backed targets.
///
/// Uses the programmatic API (not CLI subprocess) so the test runs fast
/// and is hermetic. CLI exercise is covered by §2 error-path tests.
#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift",
    feature = "hir-faber"
))]
#[test]
fn emit_fhir_round_trip() {
    const FIXTURE: &str = include_str!("fixtures/hir_artifact/hello-world.fab");

    let config = Config::default().with_dev_locale_root();
    let session = Session::new(config);
    let pack = latin_locale_pack();
    let surface = KeywordSurface::new(&pack);

    // Step 1: analyze the fixture source → original unit
    let original = analyze_source(
        &session,
        "hello-world.fab",
        FIXTURE,
        AnalyzeRequest::default(),
    )
    .expect("analyze_source failed for hello-world.fab");

    // Step 2: generate codegen output for each HIR-backed target → original codes
    let hir_targets = [
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirSwift,
        Target::HirFaber,
    ];
    let mut original_codes: Vec<(Target, String)> = Vec::new();
    for target in &hir_targets {
        let output = generate_from_analyzed(*target, &original, &surface).unwrap_or_else(|e| {
            panic!("generate_from_analyzed failed for hello-world.fab target {target:?}: {e}")
        });
        original_codes.push((*target, extract_code(&output)));
    }

    // Step 3: serialize → postcard bytes
    let artifact =
        radix::module::hir::serialize::from_analyzed(&original, "test_hash", "hello-world.fab");
    let bytes = postcard::to_allocvec(&artifact).expect("postcard serialize should succeed");

    // Step 4: load_fhir → loaded unit
    let loaded = load_fhir(&bytes).expect("load_fhir failed for hello-world.fab round-trip");

    // Step 4b: schema-v2 presentation sidecar round-trips exactly (U-4 gate).
    assert_eq!(
        loaded.presentation, artifact.presentation,
        "presentation sidecar lost or mutated across FHIR emit→load"
    );

    // Step 5: generate codegen from loaded unit, compare byte-for-byte
    for (target, original_code) in &original_codes {
        let output = generate_from_analyzed(*target, &loaded, &surface).unwrap_or_else(|e| {
            panic!(
                "generate_from_analyzed (loaded) failed for hello-world.fab target {target:?}: {e}"
            )
        });
        let loaded_code = extract_code(&output);

        if original_code != &loaded_code {
            let mismatch_pos = original_code
                .chars()
                .zip(loaded_code.chars())
                .position(|(a, b)| a != b);
            if let Some(pos) = mismatch_pos {
                let start = pos.saturating_sub(40);
                let orig_end = (pos + 40).min(original_code.len());
                let load_end = (pos + 40).min(loaded_code.len());
                panic!(
                    "EMIT→LOAD ROUND-TRIP MISMATCH (U3.4): hello-world.fab, target={target:?}\n\
                     first diff at byte offset {pos}\n\
                     original[{start}..{orig_end}]: {:?}\n\
                     loaded[{start}..{load_end}]:    {:?}",
                    &original_code[start..orig_end],
                    &loaded_code[start..load_end],
                );
            }
            panic!(
                "EMIT→LOAD ROUND-TRIP MISMATCH (U3.4): hello-world.fab, target={target:?}\n\
                 original length: {}, loaded length: {}",
                original_code.len(),
                loaded_code.len(),
            );
        }
    }
}

// ── done_when §2: CLI error paths ────────────────────────────────────────

/// Return a scratch root owned by this Cargo target directory.
fn managed_temp_root() -> PathBuf {
    let root = if let Some(root) = std::env::var_os("CARGO_TARGET_TMPDIR") {
        PathBuf::from(root)
    } else {
        let executable = std::env::current_exe().expect("resolve integration test path");
        executable
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .expect("integration binary is under target/<profile>/deps")
            .join("tmp")
    };
    std::fs::create_dir_all(&root).expect("create Cargo-managed temporary root");
    root
}

#[test]
fn emit_fhir_cli_writes_a_loadable_single_unit_artifact() {
    let root = managed_temp_root();
    let source_path = root.join("fhir-cli-success.fab");
    let output_path = root.join("nested/fhir-cli-success.fhir");
    std::fs::write(&source_path, "main { print 1 }\n").expect("write Faber source");

    let output = Command::new(faber_binary())
        .args([
            "emit",
            "-t",
            "fhir",
            source_path.to_str().expect("source path is UTF-8"),
            "-o",
            output_path.to_str().expect("output path is UTF-8"),
        ])
        .output()
        .expect("run faber emit -t fhir");
    assert!(
        output.status.success(),
        "single-file FHIR emit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&output_path).expect("read FHIR artifact");
    radix::module::hir::artifact::load_fhir(&bytes).expect("emitted unit must load");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(&format!("wrote {} bytes", bytes.len())),
        "emit should report the byte count on stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let default_path = root.join("fhir-cli-default.fab");
    std::fs::write(&default_path, "main { print 2 }\n").expect("write default source");
    let default_emit = Command::new(faber_binary())
        .args(["emit", "-t", "fhir", default_path.to_str().expect("path")])
        .output()
        .expect("run default-path FHIR emit");
    assert!(
        default_emit.status.success(),
        "default-path emit failed: {}",
        String::from_utf8_lossy(&default_emit.stderr)
    );
    assert!(default_path.with_extension("fhir").is_file());
}

#[test]
fn emit_fhir_refuses_package_path_with_build_guidance() {
    let root = managed_temp_root().join("fhir-emit-package");
    std::fs::create_dir_all(root.join("src")).expect("create package source directory");
    std::fs::write(
        root.join("faber.toml"),
        r#"[package]
name = "emit-fhir-package"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write package manifest");
    std::fs::write(root.join("src/main.fab"), "main { print 1 }\n").expect("write package entry");

    let output = Command::new(faber_binary())
        .args(["emit", "-t", "fhir", root.to_str().expect("package path")])
        .output()
        .expect("run package FHIR emit");
    assert!(
        !output.status.success(),
        "package FHIR emit must be refused"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("use `faber build -t fhir`"),
        "package refusal must point at the package build route: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `faber emit -t fhir` without a file argument → non-zero exit, error message.
#[test]
fn emit_fhir_cli_no_file() {
    let bin = faber_binary();
    let output = Command::new(&bin)
        .args(["emit", "-t", "fhir"])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {bin}: {e}"));

    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = output.status.code();

    // Should exit non-zero and report that FHIR requires a file path.
    assert_ne!(code, Some(0), "expected non-zero exit code, got {code:?}");
    assert!(
        stderr.contains("requires a file path") || stderr.contains("FHIR"),
        "expected error about file path requirement, got: {stderr}"
    );
}

/// `faber emit -t fhir nonexistent.fab` → non-zero exit, file-not-found message.
#[test]
fn emit_fhir_cli_nonexistent_file() {
    let bin = faber_binary();
    let path = managed_temp_root().join("does-not-exist-radix-u34.fab");

    let output = Command::new(&bin)
        .args([
            "emit",
            "-t",
            "fhir",
            path.to_str().expect("nonexistent path is UTF-8"),
        ])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {bin}: {e}"));

    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = output.status.code();

    assert_ne!(code, Some(0), "expected non-zero exit code, got {code:?}");
    assert!(
        stderr.contains("failed to read"),
        "expected 'failed to read' in stderr, got: {stderr}"
    );
}

/// `faber emit -t fhir /dev/null` → non-zero exit (extensionless path rejected).
///
/// The extension guard rejects any input that is not a `.fab` file, including
/// extensionless paths like `/dev/null`. The CLI must exit non-zero and report
/// that a `.fab` input file is required.
#[test]
#[cfg_attr(
    not(target_family = "unix"),
    ignore = "/dev/null requires a Unix target"
)]
fn emit_fhir_cli_dev_null() {
    let bin = faber_binary();

    let output = Command::new(&bin)
        .args(["emit", "-t", "fhir", "/dev/null"])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {bin}: {e}"));

    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = output.status.code();

    assert_ne!(code, Some(0), "expected non-zero exit code, got {code:?}");
    assert!(
        stderr.contains(".fab input"),
        "expected '.fab input' in stderr, got: {stderr}"
    );
}

/// `faber emit -t fhir` with stdin (`-`) → non-zero exit (stdin not supported).
#[test]
fn emit_fhir_cli_stdin() {
    let bin = faber_binary();

    let output = Command::new(&bin)
        .args(["emit", "-t", "fhir", "-"])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {bin}: {e}"));

    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = output.status.code();

    assert_ne!(code, Some(0), "expected non-zero exit code, got {code:?}");
    assert!(
        stderr.contains("stdin"),
        "expected error about stdin not supported, got: {stderr}"
    );
}
