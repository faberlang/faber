//! Shared MIR validation context, signature contracts, and diagnostic records.
//!
//! Validation passes and the `ValidatedMir` proof token live in `radix-mir-validate`.

pub mod context;
pub mod error;

pub use context::*;
pub use error::*;
