//! Thin standalone `FCH1` corpus target worker library and CLI runner.
//!
//! Mirrors the canonical corpus mesh protocol (`protocol_version = 1`) and drives
//! `faber_leaf::mixed_wait::MixedWaitOwner` over `faber:mesh` (`unix://`, `tcp://`,
//! `tls://`, `ws://`, `wss://`) with zero `radix` or Cranelift dependencies.

pub mod checker;
pub mod cli;
pub mod process_runner;
pub mod protocol;
pub mod protocol_error;
pub mod worker;
pub mod worker_pool;
pub mod worker_types;

#[cfg(test)]
#[path = "integration_test.rs"]
mod integration_test;
