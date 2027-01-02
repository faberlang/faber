//! Read-only candidate discovery and axis-dependency analysis for whole-space extremum optimization.

pub mod candidate;
pub mod deps;
pub mod layout;
pub mod normalize;
pub mod range_proof;
pub mod safety;

#[allow(unused_imports)]
pub use candidate::*;
#[allow(unused_imports)]
pub use deps::*;
#[allow(unused_imports)]
pub use layout::*;
#[allow(unused_imports)]
pub use normalize::*;
#[allow(unused_imports)]
pub use range_proof::*;
#[allow(unused_imports)]
pub use safety::*;

#[cfg(test)]
#[path = "candidate_test.rs"]
mod candidate_test;

#[cfg(test)]
#[path = "deps_test.rs"]
mod deps_test;

#[cfg(test)]
#[path = "layout_test.rs"]
mod layout_test;

#[cfg(test)]
#[path = "normalize_test.rs"]
mod normalize_test;

#[cfg(test)]
#[path = "range_proof_test.rs"]
mod range_proof_test;

#[cfg(test)]
#[path = "safety_test.rs"]
mod safety_test;
