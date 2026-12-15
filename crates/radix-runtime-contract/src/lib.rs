//! Runtime-contract vocabulary that the compiler and the public `faber`
//! runtime crate must agree on: the fault-code registry, the trap line and
//! exit classes, tensor and sparse-tensor error text with shape arithmetic,
//! scalar display rules, the `instans` datetime carrier, frame lifecycle
//! statuses, and the C-layout shapes of the Cranelift leaf route.
//!
//! ## Ownership
//!
//! This crate is the authority for those definitions. The runtime crate
//! (`faber::tensor`, `faber::sparsa`, `faber::display`, `faber::instans`,
//! `faber::frame`) carries faithful copies so that compile-time evaluation
//! and generated code emit byte-identical text; the copies are pinned
//! equivalent by tests here and by cross-checks in the Rust backend, and are
//! expected to become generated or committed artifacts. Nothing here lowers,
//! executes, or emits code: every module is pure data and pure functions.
//!
//! ## Boundary
//!
//! Inputs are plain values (strings, integers, slices); outputs are strings,
//! integers, `Option`s, and small structs. There is no I/O, no process
//! spawning, no global mutable state, and no diagnostics system: a failure is
//! a `None` return or a caller-visible sentinel, never a panic over data.
//! The crate exists so compiler-side consumers (`radix-mir-interpreter`, the
//! Cranelift lowering, the Rust backend's emitted contract text) need no
//! runtime dependency at build time. Generated Faber programs still *link*
//! the public `faber` crate and call `faber::Valor`, `faber::Instans`, and so
//! on at run time; that is text emission, not an import of this crate.
//!
//! ## Navigation
//!
//! `radix-module` re-exports the data modules as
//! `radix_module::runtime_contract` (all but [`fault_codes`] and
//! [`clif_shapes`]). The Rust backend keeps its emitted copy of the tensor
//! and sparsa text in `radix-hir-rust/src/runtime_contract_tensor.rs` and
//! `runtime_contract_sparsa.rs`, cross-checked byte for byte by
//! `radix-hir-rust/tests/runtime_contract_crosscheck.rs`.

/// Scale of the `d64` decimal carrier: one unit of the raw `i64` is 10⁻⁸, so
/// a stored integer represents `value / D64_SCALE` — exactly eight decimal
/// places, with no separate exponent.
pub const D64_SCALE: i64 = 100_000_000;

/// Native Clif entry argument descriptor.
pub mod clif_cli;
/// C-layout ABI shape declarations shared by the Cranelift leaf route.
pub mod clif_shapes;
/// Pure decimal carrier square-root math shared by compiler and runtime crates.
pub mod decimal;
/// Scalar display rules shared by the interpreter and emitted Rust text.
pub mod display;
/// The per-locale words a program prints for booleans, none, and tuples.
pub mod display_tokens;
/// The registry of compiler-managed fault codes (`ERRnnn`).
pub mod fault_codes;
/// Shortest round-trip decimal formatting with ties-to-even for float-store messages.
pub mod float_store;
/// Lifecycle statuses of a `sermo` (conversation) frame.
pub mod frame;
/// Pure host-lane runtime chunk policy.
pub mod host_chunks;
/// The `instans` point-in-time carrier: parse, compare, truncate, emit.
pub mod instans;
/// Portable routed expert contraction validation and evaluation.
pub mod routed_contraction;
/// Pure host block-scaled contraction validation and fused CPU accumulation.
pub mod scaled_contraction;
/// Sparse-tensor (`sparsa`) operation error text.
pub mod sparsa;
/// Tensor operation error text and shape arithmetic.
pub mod tensor;
/// Pure host tensor top-k selection contract and layout math.
pub mod tensor_topk;
/// The one stderr line and one exit class of a Faber-raised failure.
pub mod trap;
