//! The Metal MSL printer for the kernel IR (KIR).
//!
//! This crate is the Metal target leaf: it prints a validated
//! [`radix_kir::Program`] to Metal Shading Language in [`kir`]. Every device
//! route reaches Metal through KIR; there is no MIR recipe emitter here.
//!
//! `d64_msl` is the MSL helper library the printer shares with lane kernels
//! for exact decimal arithmetic.

// Structural (MSL helper text): long mechanical emitters and fail-closed
// doc/format choices.
#![allow(
    clippy::wildcard_imports,
    clippy::missing_errors_doc,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]

mod d64_msl;
pub mod document;
#[cfg(test)]
mod document_test;
pub mod kir;
pub mod protocol;

pub use document::{
    DocumentError, EmitError, EmittedProgram, emit_metal_document, emit_msl_module,
};

#[cfg(test)]
#[path = "kir_test.rs"]
mod kir_tests;

#[cfg(test)]
mod float_narrow_test;

#[cfg(test)]
#[path = "sincos_test.rs"]
mod sincos_tests;

#[cfg(test)]
mod stop_gate_test;

#[cfg(test)]
mod bool_scalar_test;

#[cfg(test)]
mod space_opt_bounds_metal_test;

#[cfg(test)]
mod space_opt_compact_metal_test;

#[cfg(test)]
mod space_opt_dense_metal_test;

#[cfg(test)]
mod space_opt_prep_metal_test;

#[cfg(test)]
mod space_opt_suffix_metal_test;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;
