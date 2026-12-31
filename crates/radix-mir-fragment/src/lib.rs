//! MIR device-fragment instantiation checks, bounded composition, and pure device-chain fusion.

/// Straight-line pure device kernel chains fused into private kernel closures before composition.
pub mod device_chain_fusion;
/// Bounded in-place expansion of concrete device calls, with fresh function-local identities.
pub mod fragment_composition;
/// Read-only call-context and specialized-signature checks before device composition.
pub mod fragment_instantiation;

#[cfg(test)]
#[path = "device_chain_fusion_repeated_operand_test.rs"]
mod device_chain_fusion_repeated_operand_test;
