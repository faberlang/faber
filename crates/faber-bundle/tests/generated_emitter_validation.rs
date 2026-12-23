#[path = "../../../emitters-gen/validate_generated.rs"]
mod validate_generated;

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
