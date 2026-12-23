//! Validation shared by the Stage-2 generated-emitter build scripts.

pub fn uses_external_norma(source: &str) -> bool {
    source
        .lines()
        .any(|line| line.trim_start().starts_with("pub use faber_gen_norma::"))
}

#[allow(dead_code)]
pub fn valid_norma_library(source: &str) -> bool {
    source
        .lines()
        .any(|line| line.starts_with("pub mod ") && line.trim_end().ends_with(" {"))
        && !source
            .lines()
            .any(|line| line.starts_with("fn main(") || line.starts_with("pub fn main("))
        && !uses_external_norma(source)
}
