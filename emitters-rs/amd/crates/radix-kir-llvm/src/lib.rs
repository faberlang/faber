//! The KIR printer for LLVM IR: [`radix_kir::Program`] to textual LLVM IR for
//! NVPTX and AMDGCN, with no LLVM installation or binding crate at build time
//! or run time.
//!
//! A downstream toolchain (`clang`, `llc`, the AMD or NVIDIA driver) compiles
//! the printed IR; [`radix_module::llvm_host`] finds those tools. The printer
//! depends on `radix-kir` and `radix-kir-math` alone: no MIR, no LLVM.

mod printer;
mod target;

pub use printer::LlvmPrinter;

#[cfg(test)]
mod printer_amd_test;
#[cfg(test)]
mod printer_test;
#[cfg(test)]
mod target_test;

#[cfg(test)]
mod bool_scalar_test;
