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
        "amd", "c", "cuda", "evm", "fortran", "go", "haskell", "isa", "metal", "pascal", "python",
        "rust", "swift", "ts", "wasm", "wgsl",
    ] {
        assert!(
            emitters.iter().any(|name| name == target),
            "missing {target}: {emitters:?}"
        );
    }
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
