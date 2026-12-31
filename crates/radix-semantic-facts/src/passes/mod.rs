//! Borrow-region CFG and origin analysis feeding `capability` and `analyzed_application`.

pub mod borrow_origins;
pub mod borrow_region;
pub mod borrow_region_cfg;

pub(crate) use radix_semantic_core::passes::{
    kernel_eligibility_report, kernel_requirements_report, method_receiver_mutation, normal_exit,
    routes, tensor_window, visibility_annotation,
};
