//! The radix-device-metal integration tests, built as one test binary.
//!
//! Each file beside this one is a module of the single `integration` test
//! target (`autotests = false` in Cargo.toml), so the crate is linked once for
//! all of them and their tests run in parallel. Feature and platform gates stay
//! on each module as its own `#![cfg(...)]`.

mod metal_binding_alignment;
mod metal_deferred_release;
mod metal_denormal_test;
mod metal_elementwise_geometry;
mod metal_float_contract;
mod metal_port_parity;
mod physical_enumeration_test;
mod session_metal_test;
