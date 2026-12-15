//! Semantic CLI annotation analysis and metadata at the module-driver boundary.
//!
//! `radix_semantic::cli` owns extraction from parsed syntax and the normalized model;
//! this module preserves the same types and analyzer entry points for driver callers.
//! Extraction precedes ordinary HIR/type analysis. A present `CliProgram` is best-effort
//! data, not proof of success: callers must reject `CliAnalysis::errors` and establish
//! target eligibility before emission. Default expressions are captured, not evaluated
//! or checked for type compatibility by the CLI extractor.
//!
//! Binding/function symbols require the originating interner; spans remain byte ranges
//! in their source body, including for mounted commands. The re-export adds no checks,
//! diagnostics, I/O, or state. `crate::codegen::cli_ir` copies admitted facts for source
//! leaves; `crate::cli_descriptor` encodes the static runtime descriptor instead.

/// CLI model and syntax-analysis API owned by `radix_semantic::cli`.
///
/// Analyzer results can retain invalid metadata alongside errors; consult their error
/// vectors rather than interpreting a nonempty command list as successful analysis.
pub use radix_semantic::cli::*;

#[cfg(test)]
#[path = "cli_test.rs"]
mod tests;
