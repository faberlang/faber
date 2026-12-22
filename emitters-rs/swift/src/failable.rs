//! Failable-function facts installed by parent analysis.
//!
//! The failable-closure fixed point is derived once in
//! `radix_hir::failable::derive_failable_defs`; `SwiftCodegen::new` consumes
//! it, and [`SwiftFailableFacts`] is the parent-install contract. Emission
//! stays in `SwiftCodegen`.

pub use radix_hir::FailableFacts;

#[cfg(test)]
#[path = "failable_test.rs"]
mod tests;
