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
