//! Direct AArch64 lowering and fixed 32-bit machine-code encoder for validated LIR.

pub mod enc;
pub(crate) mod i128_lower;
pub mod lower;
pub mod regalloc;

pub use lower::{CompiledProgram, LowerError, OptLevel, compile_program, compile_program_with_opt};
