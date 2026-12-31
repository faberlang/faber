//! Zero-dependency core primitives for generated Rust (`faber-rt-rust` and Stage-0 crates).
//!
//! Keeps `trap`, `exact`, `stdout`, `contract`, and `FaberZero` free of `rayon`, `regex`,
//! `libm`, tensors, and `faber-leaf` so Stage-0 compiler crates (`radix-target-fab`) never
//! pull host I/O or parallelism crates beneath `radix-target`.

pub mod contract;
pub mod exact;
mod exact_wide;
pub mod stdout;
pub mod trap;
pub mod zero;

pub use trap::Trap;
pub use zero::FaberZero;
