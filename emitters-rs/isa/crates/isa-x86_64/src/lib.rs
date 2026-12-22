//! Direct LIR -> x86-64 SysV AMD64 machine-code lowering and encoder.

pub mod enc;
pub(crate) mod i128_lower;
pub mod lower;

pub use lower::{CompiledProgram, LowerError, OptLevel, compile_program, compile_program_with_opt};
