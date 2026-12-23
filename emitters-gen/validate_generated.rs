//! Validation shared by the Stage-2 generated-emitter build scripts.

pub fn uses_external_norma(source: &str) -> bool {
    source
        .lines()
        .any(|line| line.trim_start().starts_with("pub use faber_gen_norma::"))
}
