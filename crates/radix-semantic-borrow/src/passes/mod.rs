//! Borrow-checking pass modules.

pub(crate) use radix_semantic_core::passes::{
    method_receiver_mutation, normal_exit, tensor_window,
};
pub(crate) use radix_semantic_facts::passes::{borrow_origins, borrow_region, borrow_region_cfg};

pub mod borrow;

#[cfg(test)]
#[path = "borrow_proof_test.rs"]
mod borrow_proof_test;
