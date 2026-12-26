//! The maximum error of each `Math` function a target documents, in ulps.
//!
//! NVPTX's row is the CUDA Math API's table: the "Mathematical Functions"
//! appendix of the CUDA C++ Programming Guide (standard functions, and the
//! non-standard table for `rsqrt`; read 2026-11-20). libdevice's accuracy is
//! what that table documents, and the operator's ruling of 2026-11-20 makes it
//! the bound the direct PTX printer's math must meet, at the default tier. The
//! guide states the values come from extensive but not exhaustive testing. The
//! exact functions (`abs`, `floor`, `ceil`, `trunc`, `sqrt`) are 0 and not
//! listed.
//!
//! The expansions that meet the `f32` bounds live in `radix-kir-math`, whose
//! tests sweep them against an `f64` reference; its own table must equal this
//! one (checked in `radix-kir-ptx`'s tests).

use crate::ir::MathFn;
use crate::target::{Target, TargetKind};
use crate::types::ScalarType;

/// One documented bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MathBound {
    pub func: MathFn,
    pub ty: ScalarType,
    /// Maximum error against the correctly rounded result, in ulps.
    pub ulps: u32,
}

const fn bound(func: MathFn, ty: ScalarType, ulps: u32) -> MathBound {
    MathBound { func, ty, ulps }
}

/// The CUDA Math API bounds, `f32` then `f64`.
pub const NVPTX_MATH_BOUNDS: &[MathBound] = &[
    bound(MathFn::Exp, ScalarType::F32, 2),
    bound(MathFn::Exp2, ScalarType::F32, 2),
    bound(MathFn::Log, ScalarType::F32, 1),
    bound(MathFn::Log2, ScalarType::F32, 1),
    bound(MathFn::Sin, ScalarType::F32, 2),
    bound(MathFn::Cos, ScalarType::F32, 2),
    bound(MathFn::Tanh, ScalarType::F32, 2),
    bound(MathFn::Erf, ScalarType::F32, 2),
    bound(MathFn::Pow, ScalarType::F32, 4),
    bound(MathFn::Rsqrt, ScalarType::F32, 2),
    bound(MathFn::Atan2, ScalarType::F32, 3),
    bound(MathFn::Hypot, ScalarType::F32, 2),
    bound(MathFn::Exp, ScalarType::F64, 1),
    bound(MathFn::Exp2, ScalarType::F64, 1),
    bound(MathFn::Log, ScalarType::F64, 1),
    bound(MathFn::Log2, ScalarType::F64, 1),
    bound(MathFn::Sin, ScalarType::F64, 2),
    bound(MathFn::Cos, ScalarType::F64, 2),
    bound(MathFn::Tanh, ScalarType::F64, 1),
    bound(MathFn::Erf, ScalarType::F64, 2),
    bound(MathFn::Pow, ScalarType::F64, 2),
    bound(MathFn::Rsqrt, ScalarType::F64, 1),
    bound(MathFn::Atan2, ScalarType::F64, 2),
    bound(MathFn::Hypot, ScalarType::F64, 2),
];

/// The `f32` `radix-kir-math` expansion bound Metal publishes at
/// `KernelTier::Default` + `Determinism::Bounded`: only `erf` lowers to
/// `kir_math_erf` at Default `Bounded`, while the remaining transcendentals
/// lower to Metal's native `precise::*` (and `1.0f / precise::sqrt` for
/// `rsqrt`), which do not publish an `radix-kir-math` ULP bound.
pub const METAL_MATH_BOUNDS: &[MathBound] = &[bound(MathFn::Erf, ScalarType::F32, 2)];

/// The `f32`-only `radix-kir-math` expansion bounds emitted on Metal under
/// `--deterministic` (`Determinism::Deterministic`; MSL has no `double`).
pub const METAL_DETERMINISTIC_MATH_BOUNDS: &[MathBound] = &[
    bound(MathFn::Exp, ScalarType::F32, 2),
    bound(MathFn::Exp2, ScalarType::F32, 2),
    bound(MathFn::Log, ScalarType::F32, 1),
    bound(MathFn::Log2, ScalarType::F32, 1),
    bound(MathFn::Tanh, ScalarType::F32, 2),
    bound(MathFn::Erf, ScalarType::F32, 2),
    bound(MathFn::Pow, ScalarType::F32, 4),
    bound(MathFn::Rsqrt, ScalarType::F32, 2),
    bound(MathFn::Atan2, ScalarType::F32, 3),
];

/// The `f32` `radix-kir-math` expansion bounds, matching CUDA Math API `f32`
/// accuracy (`radix_kir_math::bounds::BOUNDS`).
pub const EXPANSION_F32_MATH_BOUNDS: &[MathBound] = &[
    bound(MathFn::Exp, ScalarType::F32, 2),
    bound(MathFn::Exp2, ScalarType::F32, 2),
    bound(MathFn::Log, ScalarType::F32, 1),
    bound(MathFn::Log2, ScalarType::F32, 1),
    bound(MathFn::Sin, ScalarType::F32, 2),
    bound(MathFn::Cos, ScalarType::F32, 2),
    bound(MathFn::Tanh, ScalarType::F32, 2),
    bound(MathFn::Erf, ScalarType::F32, 2),
    bound(MathFn::Pow, ScalarType::F32, 4),
    bound(MathFn::Rsqrt, ScalarType::F32, 2),
    bound(MathFn::Atan2, ScalarType::F32, 3),
];

/// The `f64` `radix-kir-math` expansion bounds (`radix_kir_math::bounds::BOUNDS`).
pub const EXPANSION_F64_MATH_BOUNDS: &[MathBound] = &[
    bound(MathFn::Exp, ScalarType::F64, 1),
    bound(MathFn::Exp2, ScalarType::F64, 1),
    bound(MathFn::Log, ScalarType::F64, 1),
    bound(MathFn::Log2, ScalarType::F64, 1),
    bound(MathFn::Rsqrt, ScalarType::F64, 1),
    bound(MathFn::Sin, ScalarType::F64, 2),
    bound(MathFn::Cos, ScalarType::F64, 2),
];

fn find_bound(table: &[MathBound], func: MathFn, ty: ScalarType) -> Option<u32> {
    table
        .iter()
        .find(|b| b.func == func && b.ty == ty)
        .map(|b| b.ulps)
}

impl Target {
    /// The documented maximum error of `func` at `ty` on this target at the
    /// default tier, in ulps, when the target publishes one.
    pub fn math_ulp_bound(&self, func: MathFn, ty: ScalarType) -> Option<u32> {
        match self.kind {
            TargetKind::Nvptx => find_bound(NVPTX_MATH_BOUNDS, func, ty),
            TargetKind::Metal => find_bound(METAL_MATH_BOUNDS, func, ty),
            TargetKind::Cranelift => find_bound(EXPANSION_F32_MATH_BOUNDS, func, ty)
                .or_else(|| find_bound(EXPANSION_F64_MATH_BOUNDS, func, ty)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_publish_their_documented_bounds() {
        assert_eq!(
            Target::nvptx_sm80().math_ulp_bound(MathFn::Exp, ScalarType::F32),
            Some(2)
        );
        assert_eq!(
            Target::nvptx_sm80().math_ulp_bound(MathFn::Tanh, ScalarType::F64),
            Some(1)
        );
        // At Default Bounded, Metal uses native `precise::*` for covered
        // transcendentals and reserves `radix-kir-math` for `--deterministic`,
        // keeping only `kir_math_erf` at Default Bounded.
        assert_eq!(
            Target::metal().math_ulp_bound(MathFn::Erf, ScalarType::F32),
            Some(2)
        );
        assert_eq!(
            Target::metal().math_ulp_bound(MathFn::Exp, ScalarType::F32),
            None
        );
        assert_eq!(
            Target::metal().math_ulp_bound(MathFn::Atan2, ScalarType::F32),
            None
        );
        assert_eq!(
            Target::metal().math_ulp_bound(MathFn::Exp, ScalarType::F64),
            None
        );
        assert_eq!(
            Target::metal().math_ulp_bound(MathFn::Hypot, ScalarType::F32),
            None
        );
        assert_eq!(
            find_bound(
                METAL_DETERMINISTIC_MATH_BOUNDS,
                MathFn::Exp,
                ScalarType::F32
            ),
            Some(2)
        );
        // Cranelift publishes f32 and covered f64 expansion bounds.
        assert_eq!(
            Target::cranelift().math_ulp_bound(MathFn::Exp, ScalarType::F32),
            Some(2)
        );
        assert_eq!(
            Target::cranelift().math_ulp_bound(MathFn::Pow, ScalarType::F32),
            Some(4)
        );
        assert_eq!(
            Target::cranelift().math_ulp_bound(MathFn::Exp, ScalarType::F64),
            Some(1)
        );
        assert_eq!(
            Target::cranelift().math_ulp_bound(MathFn::Sin, ScalarType::F64),
            Some(2)
        );
        assert_eq!(
            Target::cranelift().math_ulp_bound(MathFn::Tanh, ScalarType::F64),
            None
        );
        assert_eq!(
            Target::cranelift().math_ulp_bound(MathFn::Hypot, ScalarType::F32),
            None
        );
        assert_eq!(
            Target::wgsl().math_ulp_bound(MathFn::Exp, ScalarType::F32),
            None
        );
    }

    #[test]
    fn every_transcendental_has_both_widths_on_nvptx_and_covered_widths_on_metal_and_clif() {
        let metal_default_precise = [
            MathFn::Exp,
            MathFn::Exp2,
            MathFn::Log,
            MathFn::Log2,
            MathFn::Sin,
            MathFn::Cos,
            MathFn::Tanh,
            MathFn::Pow,
            MathFn::Rsqrt,
            MathFn::Atan2,
        ];
        let metal_det_covered = [
            MathFn::Exp,
            MathFn::Exp2,
            MathFn::Log,
            MathFn::Log2,
            MathFn::Tanh,
            MathFn::Erf,
            MathFn::Pow,
            MathFn::Rsqrt,
            MathFn::Atan2,
        ];
        let f32_covered = [
            MathFn::Exp,
            MathFn::Exp2,
            MathFn::Log,
            MathFn::Log2,
            MathFn::Sin,
            MathFn::Cos,
            MathFn::Tanh,
            MathFn::Erf,
            MathFn::Pow,
            MathFn::Rsqrt,
            MathFn::Atan2,
        ];
        let f64_covered = [
            MathFn::Exp,
            MathFn::Exp2,
            MathFn::Log,
            MathFn::Log2,
            MathFn::Rsqrt,
            MathFn::Sin,
            MathFn::Cos,
        ];
        assert_eq!(
            Target::metal().math_ulp_bound(MathFn::Erf, ScalarType::F32),
            Target::nvptx_sm80().math_ulp_bound(MathFn::Erf, ScalarType::F32),
            "metal erf"
        );
        for func in metal_default_precise {
            assert_eq!(
                Target::metal().math_ulp_bound(func, ScalarType::F32),
                None,
                "metal default bounded {} uses precise::*",
                func.name()
            );
        }
        for func in metal_det_covered {
            assert_eq!(
                find_bound(METAL_DETERMINISTIC_MATH_BOUNDS, func, ScalarType::F32),
                Target::nvptx_sm80().math_ulp_bound(func, ScalarType::F32),
                "metal deterministic {}",
                func.name()
            );
        }
        for func in f32_covered {
            assert_eq!(
                Target::cranelift().math_ulp_bound(func, ScalarType::F32),
                Target::nvptx_sm80().math_ulp_bound(func, ScalarType::F32),
                "cranelift {}",
                func.name()
            );
        }
        for func in f64_covered {
            assert_eq!(
                Target::cranelift().math_ulp_bound(func, ScalarType::F64),
                Target::nvptx_sm80().math_ulp_bound(func, ScalarType::F64),
                "cranelift f64 {}",
                func.name()
            );
        }
        for func in [
            MathFn::Exp,
            MathFn::Exp2,
            MathFn::Log,
            MathFn::Log2,
            MathFn::Sin,
            MathFn::Cos,
            MathFn::Tanh,
            MathFn::Erf,
            MathFn::Pow,
            MathFn::Rsqrt,
            MathFn::Atan2,
            MathFn::Hypot,
        ] {
            for ty in [ScalarType::F32, ScalarType::F64] {
                assert!(
                    Target::nvptx_sm80().math_ulp_bound(func, ty).is_some(),
                    "{} {ty}",
                    func.name()
                );
            }
        }
    }
}
