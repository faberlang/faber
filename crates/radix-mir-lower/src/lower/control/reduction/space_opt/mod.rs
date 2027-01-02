//! Read-only candidate discovery and axis-dependency analysis for whole-space extremum optimization.

pub mod candidate;
pub mod deps;

#[allow(unused_imports)]
pub use candidate::*;
#[allow(unused_imports)]
pub use deps::*;

#[cfg(test)]
#[path = "candidate_test.rs"]
mod candidate_test;

#[cfg(test)]
#[path = "deps_test.rs"]
mod deps_test;
