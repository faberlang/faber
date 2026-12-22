//! Private, fail-closed gfx942 instruction encoding.

pub mod encode;
pub mod hazards;
pub mod inst;
pub mod printer;
pub mod select;
pub use printer::AmdDirectPrinter;

#[cfg(test)]
mod model_test;
#[cfg(test)]
mod select_test;

#[cfg(test)]
mod hazards_test;

pub mod abi;

#[cfg(test)]
mod bool_scalar_test;
