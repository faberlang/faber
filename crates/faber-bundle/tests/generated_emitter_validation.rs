#[path = "../../../emitters-gen/validate_generated.rs"]
mod validate_generated;

// Discovered disk plugins can make a target look available. Check the
// registry of the actual bundle, including when built with default features.
#[cfg(feature = "default")]
#[test]
fn default_bundle_registers_wasm_in_process() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_faber-all"))
        .args(["targets", "--json"])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert!(
        report["in_process_emitters"]
            .as_array()
            .is_some_and(|emitters| { emitters.iter().any(|target| target == "wasm") }),
        "missing bundled wasm emitter: {}",
        report["in_process_emitters"]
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
