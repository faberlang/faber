//! Exact whole-space extremum optimization analysis and lowering modules.

pub mod candidate;
pub mod deps;
pub mod device_plan;
pub mod float_contract;
pub mod float_enclosure;
pub mod float_plan;
pub mod float_refine;
pub mod float_screen;
pub mod host_bounded;
pub mod host_fold;
pub mod host_prep;
pub mod layout;
pub mod normalize;
pub mod plan;
pub mod prefix_bounds;
pub mod range_proof;
pub mod row_factors;
pub mod safety;
pub mod seed;

#[allow(unused_imports)]
pub use candidate::*;
#[allow(unused_imports)]
pub use deps::*;
#[allow(unused_imports)]
pub use device_plan::*;
#[allow(unused_imports)]
pub use float_contract::*;
#[allow(unused_imports)]
pub use float_enclosure::*;
#[allow(unused_imports)]
pub use float_plan::*;
#[allow(unused_imports)]
pub use float_refine::*;
#[allow(unused_imports)]
pub use float_screen::*;
#[allow(unused_imports)]
pub use host_bounded::*;
#[allow(unused_imports)]
pub use host_fold::*;
#[allow(unused_imports)]
pub use host_prep::*;
#[allow(unused_imports)]
pub use layout::*;
#[allow(unused_imports)]
pub use normalize::*;
#[allow(unused_imports)]
pub use plan::*;
#[allow(unused_imports)]
pub use prefix_bounds::*;
#[allow(unused_imports)]
pub use range_proof::*;
#[allow(unused_imports)]
pub use row_factors::*;
#[allow(unused_imports)]
pub use safety::*;
#[allow(unused_imports)]
pub use seed::*;

#[cfg(test)]
#[path = "candidate_test.rs"]
mod candidate_test;

#[cfg(test)]
#[path = "deps_test.rs"]
mod deps_test;

#[cfg(test)]
#[path = "device_plan_test.rs"]
mod device_plan_test;

#[cfg(test)]
#[path = "float_contract_test.rs"]
mod float_contract_test;

#[cfg(test)]
#[path = "float_enclosure_test.rs"]
mod float_enclosure_test;

#[cfg(test)]
#[path = "float_plan_test.rs"]
mod float_plan_test;

#[cfg(test)]
#[path = "float_refine_test.rs"]
mod float_refine_test;

#[cfg(test)]
#[path = "float_screen_test.rs"]
mod float_screen_test;

#[cfg(test)]
#[path = "host_bounded_test.rs"]
mod host_bounded_test;

#[cfg(test)]
#[path = "host_bounded_plan_test.rs"]
mod host_bounded_plan_test;

#[cfg(test)]
#[path = "host_fold_test.rs"]
mod host_fold_test;

#[cfg(test)]
#[path = "host_prep_test.rs"]
mod host_prep_test;

#[cfg(test)]
#[path = "layout_test.rs"]
mod layout_test;

#[cfg(test)]
#[path = "normalize_test.rs"]
mod normalize_test;

#[cfg(test)]
#[path = "plan_test.rs"]
mod plan_test;

#[cfg(test)]
#[path = "prefix_bounds_test.rs"]
mod prefix_bounds_test;

#[cfg(test)]
#[path = "prefix_bounds_oracle_test.rs"]
mod prefix_bounds_oracle_test;

#[cfg(test)]
#[path = "range_proof_test.rs"]
mod range_proof_test;

#[cfg(test)]
#[path = "row_factors_test.rs"]
mod row_factors_test;

#[cfg(test)]
#[path = "safety_test.rs"]
mod safety_test;

#[cfg(test)]
#[path = "seed_test.rs"]
mod seed_test;
