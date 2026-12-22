//! Public-clean MSL codegen, ABI, and structural assertion tests migrated from
//! `radix-kir-lower`, `radix-mir-lower`, and `mir-emit-harness`.
//!
//! Each module builds KIR (directly via `radix_kir::build` or through
//! `radix_kir_lower` recipes), validates it for `Target::metal()`, prints it
//! with `faber_emit_metal::kir::MetalPrinter` (or `MetalModule`), and asserts
//! on the emitted MSL structure without any private runtime or oracle crates.

mod codegen_assertions;
mod gemv_msl;
mod index_width;
mod sincos;
