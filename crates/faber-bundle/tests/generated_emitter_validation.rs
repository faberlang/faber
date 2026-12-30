#[path = "../../../emitters-gen/validate_generated.rs"]
mod validate_generated;

// Discovered disk plugins can make a target look available. Check the
// registry of the actual bundle, including when built with default features.
#[cfg(any(feature = "default", feature = "all-emitters"))]
#[test]
fn full_bundle_registers_every_emitter_in_process() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_faber-full"))
        .args(["targets", "--json"])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let emitters: Vec<String> = serde_json::from_value(report["in_process_emitters"].clone())?;
    for target in [
        "amd", "basic", "c", "cuda", "fortran", "go", "haskell", "isa", "metal", "odin", "pascal",
        "python", "rust", "swift", "ts", "wasm", "wgsl",
    ] {
        assert!(
            emitters.iter().any(|name| name == target),
            "missing {target}: {emitters:?}"
        );
    }
    Ok(())
}

#[cfg(any(feature = "default", feature = "all-emitters"))]
const GENERATED_HIR_TARGETS: [&str; 6] = ["wasm", "wgsl", "pascal", "fortran", "haskell", "odin"];

#[cfg(any(feature = "default", feature = "all-emitters"))]
fn repo_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[cfg(any(feature = "default", feature = "all-emitters"))]
fn isolated_command(bin: &std::path::Path, temp: &std::path::Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(bin);
    cmd.env("HOME", temp)
        .env("PATH", temp)
        .env("FABER_TOOLCHAIN_DIR", temp);
    cmd
}

#[cfg(any(feature = "default", feature = "all-emitters"))]
struct StaleHirProvider;

#[cfg(any(feature = "default", feature = "all-emitters"))]
impl faber_emitter_api::InProcessEmitter for StaleHirProvider {
    fn target(&self) -> &'static str {
        "pascal"
    }

    fn capabilities_json(&self) -> Result<String, faber_emitter_api::EmitterError> {
        Ok(r#"{
  "protocol_version": 1,
  "target": "pascal",
  "description": "Schema-incompatible test provider",
  "output_extension": "pas",
  "supports_package": false,
  "supports_build": false,
  "supports_run": false,
  "input_tiers": ["hir"],
  "schema_versions": {
    "hir": 169
  }
}"#
        .to_owned())
    }

    fn execute(
        &self,
        _request: faber_emitter_api::EmitterRequest<'_>,
    ) -> Result<faber_emitter_api::EmitterPayload, faber_emitter_api::EmitterError> {
        panic!("schema-incompatible provider must be refused before execute()");
    }
}

#[cfg(any(feature = "default", feature = "all-emitters"))]
#[test]
fn generated_hir_providers_are_available_in_process_and_emit()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_faber-full"));

    let json_output = isolated_command(bin, temp.path())
        .args(["targets", "--json"])
        .output()?;
    assert!(
        json_output.status.success(),
        "{}",
        String::from_utf8_lossy(&json_output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&json_output.stdout)?;
    let emitters: Vec<String> = serde_json::from_value(report["in_process_emitters"].clone())?;

    let table_output = isolated_command(bin, temp.path())
        .args(["targets"])
        .output()?;
    assert!(
        table_output.status.success(),
        "{}",
        String::from_utf8_lossy(&table_output.stderr)
    );
    let table = String::from_utf8(table_output.stdout)?;

    for target in GENERATED_HIR_TARGETS {
        assert!(
            emitters.iter().any(|name| name == target),
            "missing in_process_emitters entry for {target}: {emitters:?}"
        );
        let provenance = format!("plugin=in-process://faber-emit-{target}");
        let prefix = format!("{target} ");
        let row = table
            .lines()
            .find(|line| line.starts_with(&prefix) && line.contains(&provenance))
            .unwrap_or_else(|| {
                panic!("missing in-process row for {target} ({provenance}) in:\n{table}")
            });
        assert!(
            row.contains("available=yes"),
            "in-process target {target} is not available: {row}"
        );
    }

    let root = repo_root();
    let cases = [
        ("wasm", "emitters/wasm/tests/fixtures/arithmetic.fab"),
        ("wgsl", "emitters/wgsl/tests/fixtures/run/math_kernel.fab"),
        ("pascal", "emitters/pascal/tests/fixtures/run/floats.fab"),
        (
            "fortran",
            "emitters/fortran/tests/fixtures/run/arithmetic.fab",
        ),
        (
            "haskell",
            "emitters/haskell/tests/fixtures/run/arithmetic.fab",
        ),
        (
            "odin",
            "emitters/odin/tests/fixtures/run/range_bindings.fab",
        ),
    ];
    for (target, rel_fixture) in cases {
        let fixture = root.join(rel_fixture);
        let output = isolated_command(bin, temp.path())
            .args(["emit", "-t", target])
            .arg(&fixture)
            .output()?;
        assert!(
            output.status.success(),
            "{target} emit failed for {} (status {:?}):\n{}",
            fixture.display(),
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !output.stdout.is_empty(),
            "{target} emitted empty stdout for {}",
            fixture.display()
        );
        match target {
            "wasm" => {
                assert!(
                    output.stdout.starts_with(b"\0asm\x01\x00\x00\x00") && output.stdout.len() > 8,
                    "wasm output missing magic/version header ({} bytes)",
                    output.stdout.len()
                );
            }
            "wgsl" => {
                let text = std::str::from_utf8(&output.stdout)?;
                assert!(
                    text.contains("@compute") && text.contains("fn main("),
                    "unexpected wgsl output:\n{text}"
                );
            }
            "pascal" => {
                let text = std::str::from_utf8(&output.stdout)?;
                let lower = text.to_ascii_lowercase();
                assert!(
                    lower.contains("program ") && lower.contains("begin") && lower.contains("end."),
                    "unexpected pascal output:\n{text}"
                );
            }
            "fortran" => {
                let text = std::str::from_utf8(&output.stdout)?;
                let lower = text.to_ascii_lowercase();
                assert!(
                    lower.contains("program ") && lower.contains("end program"),
                    "unexpected fortran output:\n{text}"
                );
            }
            "haskell" => {
                let text = std::str::from_utf8(&output.stdout)?;
                assert!(
                    text.contains("module Main") && text.contains("main ::"),
                    "unexpected haskell output:\n{text}"
                );
            }
            "odin" => {
                let text = std::str::from_utf8(&output.stdout)?;
                assert!(
                    text.contains("package main") && text.contains("main :: proc()"),
                    "unexpected odin output:\n{text}"
                );
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[cfg(any(feature = "default", feature = "all-emitters"))]
#[test]
fn registered_schema_incompatible_provider_fails_with_e1933()
-> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os("FABER_BUNDLE_TEST_SCHEMA_MISMATCH").is_some() {
        faber_bundle::register();
        faber_emitter_api::register(&StaleHirProvider);
        assert!(faber_emitter_api::registered_targets().contains(&"pascal"));
        let fixture = repo_root().join("emitters/pascal/tests/fixtures/run/floats.fab");
        faber_cli::run_cli_with_args([
            "faber-full",
            "emit",
            "-t",
            "pascal",
            fixture.to_str().expect("UTF-8 fixture path"),
        ]);
        panic!("expected schema-incompatible provider to exit non-zero with E1933");
    }

    let temp = tempfile::tempdir()?;
    let output = isolated_command(&std::env::current_exe()?, temp.path())
        .args([
            "--exact",
            "registered_schema_incompatible_provider_fails_with_e1933",
            "--nocapture",
        ])
        .env("FABER_BUNDLE_TEST_SCHEMA_MISMATCH", "1")
        .output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "expected schema-incompatible provider to fail, got {:?}\nstderr:\n{stderr}",
        output.status.code()
    );
    assert!(
        stdout.trim() == "running 1 test" || stdout.trim().is_empty(),
        "expected no emitted stdout on E1933 refusal, got:\n{stdout}"
    );
    assert!(
        stderr.contains("E1933"),
        "expected E1933 in stderr for schema-incompatible provider, got:\n{stderr}"
    );
    assert!(
        !stderr.contains("must be refused before execute()"),
        "schema-incompatible provider execute() should not have been called:\n{stderr}"
    );
    Ok(())
}

#[test]
fn generated_emitter_must_reexport_external_norma() {
    assert!(!validate_generated::uses_external_norma(""));
    assert!(!validate_generated::uses_external_norma(
        "// pub use faber_gen_norma::sexp::*;\npub mod sexp { pub struct Tree; }"
    ));
    assert!(validate_generated::uses_external_norma(
        "pub mod sexp {\n    pub use faber_gen_norma::sexp::*;\n}\n"
    ));
}

#[test]
fn norma_must_be_a_nonempty_library_without_self_reexports() {
    assert!(!validate_generated::valid_norma_library(""));
    assert!(!validate_generated::valid_norma_library(
        "// pub mod fake {\n"
    ));
    assert!(!validate_generated::valid_norma_library(
        "pub mod csv {\n}\nfn main() {\n}\n"
    ));
    assert!(!validate_generated::valid_norma_library(
        "pub mod csv {\n    pub use faber_gen_norma::csv::*;\n}\n"
    ));
    assert!(validate_generated::valid_norma_library(
        "pub mod csv {\n    pub fn read() {}\n}\n"
    ));
}
