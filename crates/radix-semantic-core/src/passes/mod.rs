//! Small shared pass-level modules and report types owned by `radix-semantic-core`.

pub mod air_tensor_intrinsics;
pub mod borrow;
pub mod borrow_region;
pub mod borrow_region_cfg;
pub mod companion_predeclare;
pub mod companion_signature;
pub mod comptime;
pub mod const_int;
pub mod coverage;
pub mod device_helpers;
pub mod device_region_types;
pub mod exhaustive;
pub mod float_literal_fold;
pub mod import_seam;
pub mod import_target;
pub mod kernel_eligibility_device;
pub mod kernel_eligibility_pure_static;
pub mod kernel_eligibility_report;
pub mod kernel_requirements_report;
pub mod method_receiver_mutation;
pub mod normal_exit;
pub mod policy_domain;
pub mod return_path;
pub mod routes;
pub mod shared;
pub mod space_axis_bounds;
pub mod tensor_window;
pub mod visibility_annotation;

pub use const_int::{const_int_exact, const_int_value, is_const_int};
pub use radix_locale::numeric_twins::{
    binary_twin_name, in_place_binary_twin_name, in_place_unary_twin_name, unary_twin_name,
};

#[cfg(test)]
#[path = "borrow_proof_test.rs"]
mod borrow_proof_test;
