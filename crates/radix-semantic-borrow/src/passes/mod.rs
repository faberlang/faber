//! Borrow-checking pass modules.

pub(crate) use radix_semantic_core::passes::{
    borrow_origins, borrow_region, borrow_region_cfg, method_receiver_mutation, normal_exit,
    tensor_window,
};

pub mod borrow;

#[cfg(test)]
#[path = "borrow_proof_test.rs"]
mod borrow_proof_test;
