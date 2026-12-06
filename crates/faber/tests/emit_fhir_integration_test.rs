#![cfg(feature = "hir-fhir")]

//! Portable HIR emit/load round trips and CLI input/output handling.

#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift"
))]
use radix::module::codegen::{Target, generate_from_analyzed};
#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift"
))]
use radix::module::driver::{AnalyzeRequest, Session, analyze_source};
use radix::module::driver::{Config, load_portable_hir_document};
#[cfg(all(
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-swift"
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
    feature = "hir-swift"
))]
fn extract_code(output: &radix::module::Output) -> String {
    match output {
        radix::module::Output::Rust(o) => o.code.clone(),
        radix::module::Output::TypeScript(o) => o.code.clone(),
        radix::module::Output::Go(o) => o.code.clone(),
        radix::module::Output::Swift(o) => o.code.clone(),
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
    feature = "hir-swift"
))]
#[test]
fn emit_hir_round_trip() {
    const FIXTURE: &str = include_str!("fixtures/hir_artifact/hello-world.fab");

    let config = Config::default().with_dev_locale_root();
    let session = Session::new(config.clone().with_target(Target::HirFhir));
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
    ];
    let mut original_codes: Vec<(Target, String)> = Vec::new();
    for target in &hir_targets {
        let output = generate_from_analyzed(*target, &original, &surface).unwrap_or_else(|e| {
            panic!("generate_from_analyzed failed for hello-world.fab target {target:?}: {e}")
        });
        original_codes.push((*target, extract_code(&output)));
    }

    // Exercise the production document writer and loader, including the digest.
    let output = radix::services::emit_portable_hir_document(&config, "hello-world.fab", FIXTURE)
        .expect("emit portable HIR");
    let loaded = load_portable_hir_document(&config, "hello-world.hir.fab", &output.text)
        .expect("load portable HIR");

    let artifact =
        radix::module::hir::serialize::from_analyzed(&original, "test_hash", "hello-world.fab");
    assert_eq!(
        loaded.presentation, artifact.presentation,
        "presentation sidecar drift"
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
    let output_path = root.join("nested/fhir-cli-success.hir.fab");
    std::fs::write(&source_path, "main { print 1 }\n").expect("write Faber source");

    let output = Command::new(faber_binary())
        .args([
            "emit",
            "-t",
            "hir",
            source_path.to_str().expect("source path is UTF-8"),
            "-o",
            output_path.to_str().expect("output path is UTF-8"),
        ])
        .output()
        .expect("run faber emit -t hir");
    assert!(
        output.status.success(),
        "single-file FHIR emit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let config = Config::default().with_dev_locale_root();
    let document = std::fs::read_to_string(&output_path).expect("read portable HIR document");
    load_portable_hir_document(&config, "fhir-cli-success.hir.fab", &document)
        .expect("emitted unit must load");
    assert!(output.stdout.is_empty(), "-o must not also write to stdout");

    let default_emit = Command::new(faber_binary())
        .args(["emit", "-t", "hir", source_path.to_str().expect("path")])
        .output()
        .expect("run stdout HIR emit");
    assert!(
        default_emit.status.success(),
        "{}",
        String::from_utf8_lossy(&default_emit.stderr)
    );
    assert_eq!(document.as_bytes(), default_emit.stdout);
}

#[test]
fn emit_fhir_refuses_to_write_a_standalone_artifact() {
    let root = managed_temp_root();
    let source = root.join("retired-single-unit-fhir.fab");
    let output = root.join("retired-single-unit-fhir.fhir");
    std::fs::write(&source, "main { print 1 }\n").expect("write source");
    let _ = std::fs::remove_file(&output);
    let refused = Command::new(faber_binary())
        .args(["emit", "-t", "fhir"])
        .arg(&source)
        .arg("-o")
        .arg(&output)
        .output()
        .expect("run retired FHIR emission");
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    let identity = stderr.lines().find_map(|line| {
        line.strip_prefix("error[")?
            .split_once(']')
            .map(|(code, _)| code)
    });
    assert_eq!(identity, Some("E0002"), "{stderr}");
    assert!(!output.exists());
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
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.lines().any(|line| line.starts_with("error[E0002]:")),
        "{stderr}"
    );
    assert!(
        stderr.contains("use `faber build -t fhir`"),
        "package refusal must point at the package build route: {stderr}"
    );
}

/// Missing arguments must still be rejected before attempting to read stdin.
#[test]
fn emit_hir_cli_no_file() {
    let output = Command::new(faber_binary())
        .args(["emit", "-t", "hir"])
        .output()
        .expect("run emit without input");
    assert_eq!(output.status.code(), Some(64));
    assert!(output.stdout.is_empty());
}

#[test]
fn emit_hir_cli_nonexistent_file() {
    let path = managed_temp_root().join("does-not-exist-radix-u34.fab");
    let output = Command::new(faber_binary())
        .args(["emit", "-t", "hir"])
        .arg(path)
        .output()
        .expect("run emit with a missing input");
    assert_eq!(output.status.code(), Some(66));
    assert!(output.stdout.is_empty());
}

#[test]
fn emit_hir_cli_extensionless_file() {
    let path = managed_temp_root().join("portable-hir-extensionless-input");
    std::fs::write(&path, "main { print 1 }\n").expect("write extensionless source");
    let output = Command::new(faber_binary())
        .args(["emit", "-t", "hir"])
        .arg(path)
        .output()
        .expect("run emit with extensionless input");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("UTF-8 document output");
    load_portable_hir_document(
        &Config::default().with_dev_locale_root(),
        "extensionless.hir.fab",
        &text,
    )
    .expect("load HIR document emitted from extensionless input");
}

#[test]
fn emit_hir_cli_stdin() {
    use std::io::Write as _;
    use std::process::Stdio;

    let mut child = Command::new(faber_binary())
        .args(["emit", "-t", "hir", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run emit with stdin");
    child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(b"main { print 1 }\n")
        .expect("write source");
    let output = child.wait_with_output().expect("portable HIR output");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("UTF-8 document output");
    load_portable_hir_document(
        &Config::default().with_dev_locale_root(),
        "stdin.hir.fab",
        &text,
    )
    .expect("load HIR document emitted from stdin");
}
