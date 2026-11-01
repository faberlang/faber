//! Normalized CLI surface model, re-exported from `radix-semantic::cli`.
//!
//! The target-independent CLI analyzer in `radix-semantic` turns `@ cli`,
//! `@ imperium`, `@ optio`, and `@ operandus` annotations into the
//! [`CliProgram`] facts consumed after analysis. This module re-exports that
//! model under the historical `crate::cli` path so the driver, codegen
//! dispatch, the static descriptor encoder (`crate::cli_descriptor`), and
//! the leaf-IR converter (`crate::codegen::cli_ir`) all share one spelling.
//! The model, its validation rules, and the analysis entry points are owned
//! by the semantic crate; nothing is defined here.

pub use radix_semantic::cli::*;

#[cfg(test)]
#[path = "cli_test.rs"]
mod tests;
