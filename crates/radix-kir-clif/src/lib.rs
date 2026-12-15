//! Cranelift KIR printer and shared lane ABI.

pub use radix_clif_shared::*;
pub mod kir;

#[cfg(test)]
#[path = "kir_test.rs"]
mod kir_test;
