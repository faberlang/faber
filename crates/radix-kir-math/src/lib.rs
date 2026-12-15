//! Math functions as sequences of exact KIR-level operations.
//!
//! A printer that has no math library (the direct PTX printer never links
//! libdevice) prints a function as the straight-line program in this crate:
//! fused multiply-adds, exactly rounded arithmetic, integer bit operations and
//! selects ([`ir`]). Every operation is exactly rounded and nothing contracts,
//! so the result is bit-identical on any executor that implements IEEE 754.
//! The reference evaluator ([`eval`]) is such an executor and checks the
//! accuracy of each function; a printer lowers the same program one operation
//! to one instruction.
//!
//! `f32` has every function in [`Function`]; `f64` has `exp`, `exp2`, `log`, `log2`
//! and `rsqrt` ([`f64`]), and `sin` and `cos` ([`circular`]). `tools/` holds the
//! scripts that made the coefficients and constants.
//!
//! [`bounds`] records each function's maximum error in ulps: the CUDA Math API
//! values, which are what libdevice documents and what the expansions are
//! tested against.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "numerical code: x, y, r, s, z, k and their hi and lo words are the notation"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_value,
    reason = "the evaluator and the constant tables move bit patterns between widths on purpose, and a malformed program panics"
)]

pub mod bounds;
pub mod circular;
pub mod eval;
pub mod f32;
pub mod f64;
pub mod ir;
pub mod wide;

pub use bounds::{Bound, bound};
pub use ir::{Builder, Cmp, Op, Prog, Ty, V};

/// A transcendental an expansion exists for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Function {
    Exp,
    Exp2,
    Log,
    Log2,
    Sin,
    Cos,
    Tanh,
    Erf,
    Pow,
    Rsqrt,
    Atan2,
}

impl Function {
    pub const ALL: [Self; 11] = [
        Self::Exp,
        Self::Exp2,
        Self::Log,
        Self::Log2,
        Self::Sin,
        Self::Cos,
        Self::Tanh,
        Self::Erf,
        Self::Pow,
        Self::Rsqrt,
        Self::Atan2,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Exp2 => "exp2",
            Self::Log => "log",
            Self::Log2 => "log2",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Erf => "erf",
            Self::Pow => "pow",
            Self::Rsqrt => "rsqrt",
            Self::Atan2 => "atan2",
        }
    }

    /// The number of arguments.
    pub const fn arity(self) -> usize {
        match self {
            Self::Pow | Self::Atan2 => 2,
            _ => 1,
        }
    }

    /// The `f64` expansion, for the functions that have one.
    pub fn expand_f64(self) -> Option<Prog> {
        match self {
            Self::Exp => Some(f64::exp()),
            Self::Exp2 => Some(f64::exp2()),
            Self::Log => Some(f64::log()),
            Self::Log2 => Some(f64::log2()),
            Self::Rsqrt => Some(f64::rsqrt()),
            Self::Sin => Some(circular::sin()),
            Self::Cos => Some(circular::cos()),
            _ => None,
        }
    }

    /// The `f32` expansion.
    pub fn expand_f32(self) -> Prog {
        match self {
            Self::Exp => f32::exp(),
            Self::Exp2 => f32::exp2(),
            Self::Log => f32::log(),
            Self::Log2 => f32::log2(),
            Self::Sin => f32::sin(),
            Self::Cos => f32::cos(),
            Self::Tanh => f32::tanh(),
            Self::Erf => f32::erf(),
            Self::Pow => f32::pow(),
            Self::Rsqrt => f32::rsqrt(),
            Self::Atan2 => f32::atan2(),
        }
    }
}
