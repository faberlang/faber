//! Phase B command adapters and integration tests for `native_roundtrip`.

#[cfg(test)]
#[path = "adapters_test.rs"]
mod tests;

pub mod common;
pub mod coverage;
pub mod judge;
pub mod requests;
pub mod self_check;
