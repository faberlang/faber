//! The maximum error of each function, in ulps.
//!
//! Values are the CUDA Math API's, from the "Mathematical Functions" appendix
//! of the CUDA C++ Programming Guide (the standard-function and non-standard
//! tables; fetched 2026-11-20). libdevice's accuracy is what those tables
//! document, and the operator's ruling of 2026-11-20 makes them the bound the
//! direct PTX path must meet. The guide states the values come from extensive
//! but not exhaustive testing.

use crate::Function;
use crate::ir::Ty;

/// A documented maximum error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    pub function: Function,
    pub ty: Ty,
    /// The maximum error against the correctly rounded result, in ulps.
    pub ulps: u32,
}

const fn entry(function: Function, ty: Ty, ulps: u32) -> Bound {
    Bound { function, ty, ulps }
}

/// Every bound, `f32` then `f64`.
pub const BOUNDS: &[Bound] = &[
    entry(Function::Exp, Ty::F32, 2),
    entry(Function::Exp2, Ty::F32, 2),
    entry(Function::Log, Ty::F32, 1),
    entry(Function::Log2, Ty::F32, 1),
    entry(Function::Sin, Ty::F32, 2),
    entry(Function::Cos, Ty::F32, 2),
    entry(Function::Tanh, Ty::F32, 2),
    entry(Function::Erf, Ty::F32, 2),
    entry(Function::Pow, Ty::F32, 4),
    entry(Function::Rsqrt, Ty::F32, 2),
    entry(Function::Atan2, Ty::F32, 3),
    entry(Function::Exp, Ty::F64, 1),
    entry(Function::Exp2, Ty::F64, 1),
    entry(Function::Log, Ty::F64, 1),
    entry(Function::Log2, Ty::F64, 1),
    entry(Function::Rsqrt, Ty::F64, 1),
    entry(Function::Sin, Ty::F64, 2),
    entry(Function::Cos, Ty::F64, 2),
];

/// The documented bound of `function` at `ty`.
pub fn bound(function: Function, ty: Ty) -> Option<Bound> {
    BOUNDS
        .iter()
        .copied()
        .find(|b| b.function == function && b.ty == ty)
}
