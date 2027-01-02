//! Read-only candidate discovery for whole-space extremum optimization.

pub mod candidate;

#[allow(unused_imports)]
pub use candidate::*;

#[cfg(test)]
#[path = "candidate_test.rs"]
mod candidate_test;
